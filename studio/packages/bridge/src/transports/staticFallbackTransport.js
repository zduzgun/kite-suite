import {
  FrameKind,
  decodeKiteFrame,
  decodePosePayload,
  encodeKiteFrame,
  encodePosePayload,
  fnv1a32,
} from '../proto.js';
import {
  AtomSourceKind,
  BatchExportFormat,
  CofactorRetention,
  ComputeDevice,
  ExecutionProfile,
  FlexibleSideChainMode,
  KiteErrorCode,
  KiteProfile,
  KiteStudioError,
  LigandFormat,
  MeasurementKind,
  MetalRetention,
  ProtonationMode,
  ReceptorFormat,
  ScoringFunction,
  SecondaryStructureKind,
  WaterRetention,
  createDefaultPrepConfig,
  normalizeBatchDockingSpec,
  normalizeDockingSpec,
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
  STATIC_COMPLEXES,
  AA3_TO_1,
  fnv1aHex,
  normalizeExportFormat,
  exportMimeType,
  exportFilename,
  sanitizeIdentifier,
  detectReceptorFormat,
  detectLigandFormat,
  normalizeCoordsArg,
  parseMmcifAtoms,
  buildPdbTextFromAtoms,
  parsePdbForFallback,
  finalizeParsedLigand,
  parseSdfRecords,
  parseMol2Records,
  buildCsvBytes,
  buildAffinityCsvBytes,
  buildXlsxBytes,
  computeFallbackInteractions,
  buildFallbackInteractionDiagram2d,
  createLatestWinsDispatcher,
  nextRequestId,
} from '../bridgeUtils.js';

function mulberry32(seed) {
  let a = (Number(seed) >>> 0) || 1;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class StaticFallbackTransport {
  constructor() {
    this.kind = 'vite-static';
    this._pdbCache = new Map();
    this._complexDataCache = new Map();
    this._uploadedReceptors = new Map();
    this._ligands = new Map();
    this._batchReports = new Map();
    this._batchCancels = new Map();
    this._cancelAllBatches = false;
    this._lastBatchCentroid = new Map();
    this._activeTimer = null;
  }

  async getRawPdbText(id) {
    const key = String(id || '').toUpperCase();
    const uploaded = this._uploadedReceptors.get(key);
    if (uploaded) return uploaded.pdbText;
    if (STATIC_COMPLEXES.some((entry) => entry.id === key)) {
      return (await this._ensurePdb(key)).pdbText;
    }
    return null;
  }

  async _ensurePdb(id) {
    const key = String(id || '').toUpperCase();
    const uploaded = this._uploadedReceptors.get(key);
    if (uploaded) {
      return { entry: uploaded.entry, pdbText: uploaded.pdbText };
    }
    const entry =
      STATIC_COMPLEXES.find((c) => c.id.toUpperCase() === key) ||
      STATIC_COMPLEXES[0];
    if (!this._pdbCache.has(entry.id)) {
      let text = null;
      if (typeof fetch === 'function') {
        try {
          const resp = await fetch(entry.file);
          if (resp.ok) {
            text = await resp.text();
          }
        } catch {
          // Fall through to Node fs asset fallback when running outside Vite dev server
        }
      }
      if (text === null && typeof process !== 'undefined' && process.versions?.node) {
        try {
          const fsMod = await import(/* @vite-ignore */ 'node:fs/promises');
          const assetUrl = new URL(
            `../../../../apps/shell-tauri/public/data/${entry.id}.pdb`,
            import.meta.url
          );
          text = await fsMod.readFile(assetUrl, 'utf8');
        } catch {
          // Ignore and throw below
        }
      }
      if (text === null) {
        throw new KiteStudioError({
          code: KiteErrorCode.IoError,
          message: `Static PDB fetch failed: ${entry.file}`,
        });
      }
      this._pdbCache.set(entry.id, text);
    }
    return { entry, pdbText: this._pdbCache.get(entry.id) };
  }

  async _ensureComplexData(id) {
    const { entry, pdbText } = await this._ensurePdb(id);
    const cached = this._complexDataCache.get(entry.id);
    if (cached && cached.pdbText === pdbText) {
      return cached;
    }
    const parsed = parsePdbForFallback(pdbText, entry.ligand_res);

    const helixByChain = new Map();
    for (const h of parsed.helices) {
      if (!helixByChain.has(h.chain)) helixByChain.set(h.chain, []);
      helixByChain.get(h.chain).push(h);
    }
    const sheetByChain = new Map();
    for (const s of parsed.sheets) {
      if (!sheetByChain.has(s.chain)) sheetByChain.set(s.chain, []);
      sheetByChain.get(s.chain).push(s);
    }

    const chainOrder = [];
    const chainResMaps = new Map();
    for (const atom of parsed.proteinAtoms) {
      if (!chainResMaps.has(atom.chain)) {
        chainResMaps.set(atom.chain, new Map());
        chainOrder.push(atom.chain);
      }
      const resMap = chainResMaps.get(atom.chain);
      const rKey = `${atom.resSeq}:${atom.insCode || ' '}`;
      let resEntry = resMap.get(rKey);
      if (!resEntry) {
        let ss = SecondaryStructureKind.Coil;
        const hSpans = helixByChain.get(atom.chain) || [];
        if (hSpans.some((h) => atom.resSeq >= h.start && atom.resSeq <= h.end)) {
          ss = SecondaryStructureKind.Helix;
        } else {
          const sSpans = sheetByChain.get(atom.chain) || [];
          if (sSpans.some((s) => atom.resSeq >= s.start && atom.resSeq <= s.end)) {
            ss = SecondaryStructureKind.Sheet;
          }
        }
        resEntry = {
          chain: atom.chain,
          res_seq: atom.resSeq,
          ins_code: atom.insCode || ' ',
          res_name: atom.resName,
          code1: AA3_TO_1[atom.resName] || 'X',
          ss,
          ca_coords: null,
          atoms: [],
        };
        resMap.set(rKey, resEntry);
      }
      resEntry.atoms.push(atom);
      if (atom.name === 'CA' && !resEntry.ca_coords) {
        resEntry.ca_coords = [
          Number(atom.x.toFixed(3)),
          Number(atom.y.toFixed(3)),
          Number(atom.z.toFixed(3)),
        ];
      }
    }

    const chains = chainOrder.map((chainId) => {
      const residues = Array.from(chainResMaps.get(chainId).values());
      return {
        chain_id: chainId,
        residue_count: residues.length,
        residues,
      };
    });

    const data = { entry, pdbText, parsed, chains };
    this._complexDataCache.set(entry.id, data);
    return data;
  }

  _resolveActiveLigandAtoms(data, ligandId = null, centeredCoords = null) {
    const normalizedCoords = normalizeCoordsArg(centeredCoords);
    let baseAtoms = data.parsed.ligandAtoms;
    let centroid = data.parsed.centroid;
    let fallbackChain = baseAtoms[0]?.chain || 'B';
    let fallbackResSeq = baseAtoms[0]?.resSeq ?? 1;
    let fallbackResName = data.parsed.ligandRes || 'LIG';

    if (ligandId) {
      const stored = this._ligands.get(String(ligandId));
      if (!stored) {
        throw new KiteStudioError({
          code: KiteErrorCode.LigandNotFound,
          message: `Ligand "${ligandId}" not found in session library`,
          field: 'ligand_id',
        });
      }
      baseAtoms = stored.heavyAtoms;
      centroid =
        this._lastBatchCentroid.get(data.entry.id) ||
        (data.parsed.ligandAtoms.length > 0 ? data.parsed.centroid : [0, 0, 0]);
      fallbackChain = 'L';
      fallbackResSeq = 1;
      fallbackResName = sanitizeIdentifier(stored.item.name, 'LIG', 12);
    }

    if (normalizedCoords && normalizedCoords.length > 0) {
      if (
        normalizedCoords.length % 3 !== 0 ||
        (baseAtoms.length > 0 && normalizedCoords.length < baseAtoms.length * 3)
      ) {
        throw new KiteStudioError({
          code: KiteErrorCode.InvalidLigandCoords,
          message: `Invalid centered ligand coordinates: expected ${baseAtoms.length * 3} floats, got ${normalizedCoords.length}`,
          field: 'centered_ligand_coords',
        });
      }
      return baseAtoms.map((a, idx) => ({
        name: a.name,
        resName: a.resName || fallbackResName,
        chain: a.chain || fallbackChain,
        resSeq: Number.isFinite(a.resSeq) ? a.resSeq : fallbackResSeq,
        elem: a.elem,
        x: Number(normalizedCoords[idx * 3]) + centroid[0],
        y: Number(normalizedCoords[idx * 3 + 1]) + centroid[1],
        z: Number(normalizedCoords[idx * 3 + 2]) + centroid[2],
      }));
    }

    return baseAtoms.map((a) => ({
      name: a.name,
      resName: a.resName || fallbackResName,
      chain: a.chain || fallbackChain,
      resSeq: Number.isFinite(a.resSeq) ? a.resSeq : fallbackResSeq,
      elem: a.elem,
      x: a.x,
      y: a.y,
      z: a.z,
    }));
  }

  _resolveMeasurementAtom(sel, idx, data, activeLigandAtoms) {
    const chainUpper = String(sel.chain || '').trim().toUpperCase();
    const atomUpper = String(sel.atom_name || '').trim().toUpperCase();
    const resUpper = sel.res_name ? String(sel.res_name).trim().toUpperCase() : '';

    const findMatch = (pool) => {
      if (
        !atomUpper &&
        Number.isInteger(sel.atom_index) &&
        sel.atom_index >= 0 &&
        sel.atom_index < pool.length
      ) {
        return pool[sel.atom_index];
      }
      const candidates = pool.filter((a) => {
        if (chainUpper && String(a.chain || '').toUpperCase() !== chainUpper) return false;
        if (Number.isInteger(sel.res_seq) && a.resSeq !== sel.res_seq) return false;
        if (atomUpper && String(a.name || '').toUpperCase() !== atomUpper) return false;
        return true;
      });
      if (candidates.length === 0) return null;
      if (resUpper) {
        const exactRes = candidates.find((a) => String(a.resName || '').toUpperCase() === resUpper);
        if (exactRes) return exactRes;
      }
      return candidates[0];
    };

    let matched = null;
    if (sel.source === AtomSourceKind.Ligand) {
      if (
        Number.isInteger(sel.atom_index) &&
        sel.atom_index >= 0 &&
        sel.atom_index < activeLigandAtoms.length
      ) {
        const byIdx = activeLigandAtoms[sel.atom_index];
        if (!atomUpper || String(byIdx.name || '').toUpperCase() === atomUpper) {
          matched = byIdx;
        }
      }
      if (!matched) {
        matched =
          activeLigandAtoms.find((a) => {
            if (atomUpper && String(a.name || '').toUpperCase() !== atomUpper) return false;
            if (resUpper && String(a.resName || '').toUpperCase() !== resUpper) return false;
            return true;
          }) || null;
      }
    } else if (sel.source === AtomSourceKind.Metal) {
      matched = findMatch(data.parsed.metalAtoms);
    } else {
      matched = findMatch(data.parsed.proteinAtoms);
    }

    if (Array.isArray(sel.coords_override)) {
      const resName = (
        matched?.resName ||
        sel.res_name ||
        (sel.source === AtomSourceKind.Ligand ? 'LIG' : 'ATM')
      ).toUpperCase();
      const chain = matched?.chain || sel.chain || (sel.source === AtomSourceKind.Ligand ? 'L' : 'A');
      const resSeq = matched?.resSeq ?? (Number.isFinite(sel.res_seq) ? sel.res_seq : 0);
      const atomName = matched?.name || sel.atom_name || `A${idx + 1}`;
      const elem = matched?.elem || atomName.replace(/[^A-Za-z]/g, '').slice(0, 1).toUpperCase() || 'C';
      return {
        label: `${resName} ${chain}:${resSeq}.${atomName}`,
        source: sel.source,
        chain,
        res_seq: resSeq,
        res_name: resName,
        atom_name: atomName,
        elem,
        coords: [
          Number(sel.coords_override[0]),
          Number(sel.coords_override[1]),
          Number(sel.coords_override[2]),
        ],
      };
    }

    if (!matched) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidMeasurement,
        message: `Unable to resolve ${sel.source} atom "${sel.chain}:${sel.res_seq}.${sel.atom_name}" at index ${idx}`,
        field: 'atoms',
      });
    }

    return {
      label: `${matched.resName} ${matched.chain}:${matched.resSeq}.${matched.name}`,
      source: sel.source,
      chain: matched.chain,
      res_seq: matched.resSeq,
      res_name: matched.resName,
      atom_name: matched.name,
      elem: matched.elem,
      coords: [matched.x, matched.y, matched.z],
    };
  }

  async getManifest() {
    return {
      app: 'KITE Studio',
      version: '0.1.0',
      transport: this.kind,
      protocolVersion: 1,
      capabilities: await this.getDockingCapabilities(),
      note: 'Static Vite fallback (run inside Tauri v2 or ?daemon= for Rust binary IPC)',
    };
  }

  async getProjectAudit() {
    return {
      active_project: null,
      integrity: null,
      run_manifests: [],
      uploaded_receptors: this._uploadedReceptors?.size ?? 0,
      ligands: this._ligands?.size ?? 0,
      batch_reports: this._batchReports?.size ?? 0,
      md_sessions: 0,
      provenance_entries: 0,
    };
  }

  async saveProject() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnsupportedFormat,
      message: 'Signed .kiteproj archives require KITE Studio Desktop or local kite-studiod daemon.',
    });
  }

  async loadProject() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnsupportedFormat,
      message: 'Signed .kiteproj archives require KITE Studio Desktop or local kite-studiod daemon.',
    });
  }

  async inspectProject() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnsupportedFormat,
      message: 'Signed .kiteproj archives require KITE Studio Desktop or local kite-studiod daemon.',
    });
  }

  async listComplexes() {
    return [
      ...STATIC_COMPLEXES,
      ...Array.from(this._uploadedReceptors.values()).map((u) => u.summary),
    ];
  }

  async uploadReceptor({ filename, content, id = null, format = null }) {
    const rawName = String(filename || 'receptor.pdb');
    const rawContent = String(content || '');
    if (!rawContent.trim()) {
      throw new KiteStudioError({
        code: KiteErrorCode.ParseError,
        message: 'Uploaded receptor file is empty',
        field: 'content',
      });
    }
    const fmt = detectReceptorFormat(rawName, rawContent, format);
    const stem = rawName.replace(/^.*[\\/]/, '').replace(/\.[^.]+$/, '') || 'UPLOADED';
    const desiredBase = sanitizeIdentifier(id || stem, 'RECEPTOR', 48).toUpperCase();
    const usedIds = new Set([
      ...STATIC_COMPLEXES.map((c) => c.id.toUpperCase()),
      ...this._uploadedReceptors.keys(),
    ]);
    let allocatedId = desiredBase;
    let suffix = 2;
    while (usedIds.has(allocatedId)) {
      allocatedId = `${desiredBase.slice(0, 42)}_${suffix++}`;
    }

    let pdbText = rawContent;
    if (fmt === ReceptorFormat.Mmcif) {
      const cifAtoms = parseMmcifAtoms(rawContent);
      if (cifAtoms.length === 0) {
        throw new KiteStudioError({
          code: KiteErrorCode.ParseError,
          message: `No _atom_site coordinates found in mmCIF file "${rawName}"`,
          field: 'content',
        });
      }
      pdbText = buildPdbTextFromAtoms(rawName, cifAtoms);
    }

    const parsed = parsePdbForFallback(pdbText, '');
    if (parsed.proteinAtoms.length === 0 && parsed.ligandAtoms.length === 0) {
      throw new KiteStudioError({
        code: KiteErrorCode.ParseError,
        message: `No ATOM/HETATM coordinates found in receptor "${rawName}"`,
        field: 'content',
      });
    }

    const summary = {
      id: allocatedId,
      title: `${rawName.replace(/^.*[\\/]/, '')} (${fmt.toUpperCase()})`,
      ligand_res: parsed.ligandRes || '',
      protein_atom_count: parsed.proteinAtoms.length,
      ligand_atom_count: parsed.ligandAtoms.length,
      chain_ids: parsed.chainIds,
      fnv1a_hex: fnv1aHex(rawContent),
    };
    const entry = {
      id: allocatedId,
      title: summary.title,
      ligand_res: summary.ligand_res,
      file: null,
    };
    this._uploadedReceptors.set(allocatedId, { entry, summary, pdbText, format: fmt });
    const prep_report = await this.getReceptorPrep(allocatedId, null);
    return {
      summary,
      format: fmt,
      is_user_uploaded: true,
      prep_report,
    };
  }

  async uploadLigands({ filename, content, format = null }) {
    const rawName = String(filename || 'ligands.sdf').replace(/^.*[\\/]/, '');
    const rawContent = String(content || '');
    if (!rawContent.trim()) {
      throw new KiteStudioError({
        code: KiteErrorCode.ParseError,
        message: `Ligand file "${rawName}" is empty`,
        field: 'content',
      });
    }
    const fmt = detectLigandFormat(rawName, rawContent, format);
    const { parsed, skipped } =
      fmt === LigandFormat.Mol2
        ? parseMol2Records(rawContent, rawName)
        : parseSdfRecords(rawContent, rawName);

    const added = [];
    for (let idx = 0; idx < parsed.length; idx++) {
      const rec = parsed[idx];
      const baseId = sanitizeIdentifier(rec.name, `lig_${idx + 1}`, 64);
      let ligId = baseId;
      let counter = 2;
      while (this._ligands.has(ligId)) {
        ligId = `${baseId.slice(0, 56)}_${counter++}`;
      }
      const item = {
        ligand_id: ligId,
        name: rec.name,
        source_file: rec.source_file,
        format: rec.format,
        heavy_atom_count: rec.heavy_atom_count,
        total_atom_count: rec.total_atom_count,
        rotatable_bonds: rec.rotatable_bonds,
        molecular_weight: rec.molecular_weight,
        formula: rec.formula,
        has_3d_coords: rec.has_3d_coords,
        fnv1a_hex: rec.fnv1a_hex,
        properties: rec.properties,
        atoms: rec.atoms,
        bonds: rec.bonds,
      };
      this._ligands.set(ligId, { item, heavyAtoms: rec.heavyAtoms });
      added.push(item);
    }

    return {
      added,
      skipped,
      total_library_count: this._ligands.size,
    };
  }

  async listLigands() {
    return Array.from(this._ligands.values()).map((v) => v.item);
  }

  async removeLigand(ligandId) {
    return this._ligands.delete(String(ligandId || ''));
  }

  async clearLigands() {
    const n = this._ligands.size;
    this._ligands.clear();
    return n;
  }

  async loadComplexPdb(id) {
    const t0 = performance.now();
    const { entry, pdbText } = await this._ensurePdb(id);

    const encoded = encodeKiteFrame({
      kind: FrameKind.TopologyBytes,
      requestId: nextRequestId(),
      elementCount: pdbText.length,
      payload: new TextEncoder().encode(pdbText),
    });
    const decoded = decodeKiteFrame(encoded.buffer, { verifyChecksum: true });
    const roundTripMs = performance.now() - t0;

    return {
      id: entry.id,
      format: 'pdb',
      parsedComplex: null,
      pdbText,
      ligandRes: entry.ligand_res || null,
      transferBytes: encoded.byteLength,
      payloadBytes: decoded.header.payloadLen,
      elementCount: decoded.header.elementCount,
      roundTripMs,
      checksumOk: decoded.header.checksumOk,
      requestId: decoded.header.requestId,
    };
  }

  async getDockingCapabilities() {
    const cores =
      typeof navigator !== 'undefined' && navigator.hardwareConcurrency
        ? navigator.hardwareConcurrency
        : 4;
    return {
      profiles: [KiteProfile.Hop, KiteProfile.Cruise, KiteProfile.Soar, KiteProfile.Apex],
      search_engines: ['kite3', 'qvina2', 'gnina', 'kite_ga'],
      scoring_functions: [ScoringFunction.ApexConsensus],
      compute_devices: [ComputeDevice.Auto, ComputeDevice.Cpu, ComputeDevice.Cuda],
      execution_profiles: [ExecutionProfile.Auto, ExecutionProfile.ExternalBinary],
      water_retention_modes: Object.values(WaterRetention),
      cofactor_retention_modes: Object.values(CofactorRetention),
      metal_retention_modes: Object.values(MetalRetention),
      protonation_modes: Object.values(ProtonationMode),
      flexible_side_chain_modes: Object.values(FlexibleSideChainMode),
      detected_cpu_cores: cores,
      kite_bin_path_env_set: false,
      builtin_engine_version: '',
      builtin_apex: false,
      resolved_kite_bin_path: null,
      binary_version: null,
      discovered_binaries: [],
      supports_apex_plus: false,
      supports_boltz2_affinity: false,
      supports_universal_rescore: false,
      resolved_affinity_bin_path: null,
      affinity_binary_version: null,
      profiles_detail: [
        { id: 'hop', label: 'Hop (fast)', engines: ['kite3'], is_default: false },
        { id: 'cruise', label: 'Cruise (balanced)', engines: ['qvina2', 'kite_ga'], is_default: true },
        { id: 'soar', label: 'Soar (deep)', engines: ['kite3', 'qvina2', 'kite_ga'], is_default: false },
        { id: 'apex', label: 'Apex (max)', engines: ['kite3', 'qvina2', 'gnina', 'kite_ga'], is_default: false },
      ],
      pipelines: ['dock', 'dock_native', 'gnina_original'],
      pocket_formats: ['box_json', 'config_txt'],
      resource_presets: [60, 80, 100],
      default_calibration_path: null,
      calibration_available: false,
    };
  }

  async getReceptorPrep(id, prepConfig = null) {
    const defaults = createDefaultPrepConfig();
    const prep = prepConfig ? { ...defaults, ...prepConfig } : defaults;
    const { entry, pdbText } = await this._ensurePdb(id);
    const parsed = parsePdbForFallback(pdbText, entry.ligand_res);
    const warnings = [];
    if (parsed.metalCofactors.length > 0 && prep.metal_retention !== MetalRetention.StripAll) {
      warnings.push(
        `Metal/cofactor detected (${parsed.metalCofactors.join(', ')}): preserve coordination sphere during prep.`
      );
    } else if (parsed.metalCofactors.length === 0) {
      warnings.push('No catalytic metal cofactors detected; standard receptor prep is safe.');
    }
    if (parsed.waterCount > 0) {
      warnings.push(
        `${parsed.waterCount} crystallographic HOH waters present (strip bulk waters unless pocket-bridging).`
      );
    }

    let retainedWaters = 0;
    if (prep.water_retention === WaterRetention.RetainAll) {
      retainedWaters = parsed.waterCount;
    } else if (prep.water_retention === WaterRetention.RetainBridging) {
      retainedWaters = Math.min(parsed.waterCount, Math.max(0, Math.round(parsed.waterCount * 0.15)));
    }

    const retainedCofactors =
      prep.cofactor_retention === CofactorRetention.StripAll ? [] : [...parsed.metalCofactors];
    const flexMode = prep.flexible_side_chains?.mode || FlexibleSideChainMode.Rigid;
    const flexibleResidues =
      flexMode === FlexibleSideChainMode.ExplicitResidues
        ? [...(prep.flexible_side_chains?.residues || [])]
        : [];

    return {
      complex_id: entry.id,
      protein_atoms: parsed.proteinAtoms.length,
      ligand_atoms: parsed.ligandAtoms.length,
      water_count: parsed.waterCount,
      metal_cofactors: parsed.metalCofactors,
      warnings,
      retained_waters: retainedWaters,
      retained_cofactors: retainedCofactors,
      protonation_mode: prep.protonation_mode || ProtonationMode.PhysiologicalPh74,
      flexible_residues: flexibleResidues,
      ligand_rotatable_bonds: Math.max(0, Math.floor(parsed.ligandAtoms.length / 6)),
    };
  }

  async autoGridBox(id, padding = 4.0) {
    const { entry, pdbText } = await this._ensurePdb(id);
    const parsed = parsePdbForFallback(pdbText, entry.ligand_res);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const a of parsed.ligandAtoms) {
      if (a.x < minX) minX = a.x;
      if (a.y < minY) minY = a.y;
      if (a.z < minZ) minZ = a.z;
      if (a.x > maxX) maxX = a.x;
      if (a.y > maxY) maxY = a.y;
      if (a.z > maxZ) maxZ = a.z;
    }
    if (!Number.isFinite(minX)) {
      return { center: [0, 0, 0], size: [16, 16, 16], padding_angstrom: padding };
    }
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const sx = Math.min(200.0, Math.max(12.0, (maxX - minX) + 2 * padding));
    const sy = Math.min(200.0, Math.max(12.0, (maxY - minY) + 2 * padding));
    const sz = Math.min(200.0, Math.max(12.0, (maxZ - minZ) + 2 * padding));
    return {
      center: [Number(cx.toFixed(3)), Number(cy.toFixed(3)), Number(cz.toFixed(3))],
      size: [Number(sx.toFixed(3)), Number(sy.toFixed(3)), Number(sz.toFixed(3))],
      padding_angstrom: padding,
    };
  }

  async wholeReceptorGridBox(id, padding = 4.0) {
    const { entry, pdbText } = await this._ensurePdb(id);
    const parsed = parsePdbForFallback(pdbText, entry.ligand_res);
    const recAtoms = [...(parsed.proteinAtoms || []), ...(parsed.metalAtoms || [])];
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const a of recAtoms) {
      if (a.x < minX) minX = a.x;
      if (a.y < minY) minY = a.y;
      if (a.z < minZ) minZ = a.z;
      if (a.x > maxX) maxX = a.x;
      if (a.y > maxY) maxY = a.y;
      if (a.z > maxZ) maxZ = a.z;
    }
    if (!Number.isFinite(minX)) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidGridBox,
        message: `Complex "${entry.id}" contains no receptor atoms for blind grid box sizing`,
        field: 'grid_box',
      });
    }
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const sx = Math.min(200.0, Math.max(12.0, (maxX - minX) + 2 * padding));
    const sy = Math.min(200.0, Math.max(12.0, (maxY - minY) + 2 * padding));
    const sz = Math.min(200.0, Math.max(12.0, (maxZ - minZ) + 2 * padding));
    return {
      center: [Number(cx.toFixed(3)), Number(cy.toFixed(3)), Number(cz.toFixed(3))],
      size: [Number(sx.toFixed(3)), Number(sy.toFixed(3)), Number(sz.toFixed(3))],
      padding_angstrom: padding,
    };
  }

  async analyzeInteractions(id, centeredCoords = null, ligandId = null) {
    const { entry, pdbText } = await this._ensurePdb(id);
    const parsed = parsePdbForFallback(pdbText, entry.ligand_res);
    if (ligandId) {
      const stored = this._ligands.get(String(ligandId));
      if (!stored) {
        throw new KiteStudioError({
          code: KiteErrorCode.LigandNotFound,
          message: `Ligand "${ligandId}" not found in session library`,
          field: 'ligand_id',
        });
      }
      const centroid =
        this._lastBatchCentroid.get(entry.id) ||
        (parsed.ligandAtoms.length > 0 ? parsed.centroid : [0, 0, 0]);
      return computeFallbackInteractions(
        parsed,
        normalizeCoordsArg(centeredCoords),
        stored.heavyAtoms,
        centroid
      );
    }
    return computeFallbackInteractions(parsed, normalizeCoordsArg(centeredCoords));
  }

  async getComplexSequence(id, { ligandId = null, centeredCoords = null, ligand_id = null, centeredLigandCoords = null } = {}) {
    const resolvedLigandId = ligandId ?? ligand_id ?? null;
    const resolvedCoords = centeredCoords ?? centeredLigandCoords ?? null;
    const data = await this._ensureComplexData(id);
    const activeLigandAtoms = this._resolveActiveLigandAtoms(data, resolvedLigandId, resolvedCoords);

    let totalResidues = 0;
    let pocketResidueCount = 0;
    const pocketAtoms = [];

    const chains = data.chains.map((ch) => {
      const residues = ch.residues.map((r) => {
        totalResidues++;
        let isPocket = false;
        if (activeLigandAtoms.length > 0) {
          outer: for (const pa of r.atoms) {
            for (const la of activeLigandAtoms) {
              const dx = pa.x - la.x;
              const dy = pa.y - la.y;
              const dz = pa.z - la.z;
              if (dx * dx + dy * dy + dz * dz <= 25.0) {
                isPocket = true;
                break outer;
              }
            }
          }
        }
        if (isPocket) {
          pocketResidueCount++;
          for (const pa of r.atoms) {
            pocketAtoms.push(pa);
          }
        }
        return {
          chain: r.chain,
          res_seq: r.res_seq,
          ins_code: r.ins_code,
          res_name: r.res_name,
          code1: r.code1,
          ss: r.ss,
          is_pocket: isPocket,
          atom_count: r.atoms.length,
          ca_coords: r.ca_coords ? [...r.ca_coords] : null,
        };
      });
      return {
        chain_id: ch.chain_id,
        residue_count: residues.length,
        residues,
      };
    });

    const selectableAtoms = [];
    const appendSelectableAtoms = (atoms, source) => {
      atoms.forEach((a, idx) => {
        selectableAtoms.push({
          atom_key: `${source}:${a.chain}:${a.resSeq}:${a.name}:${idx}`,
          label: `${a.resName} ${a.chain}:${a.resSeq}.${a.name}`,
          source,
          chain: a.chain,
          res_seq: a.resSeq,
          res_name: a.resName,
          atom_name: a.name,
          elem: a.elem,
          coords: [Number(a.x.toFixed(3)), Number(a.y.toFixed(3)), Number(a.z.toFixed(3))],
        });
      });
    };

    const receptorSelectableSource =
      pocketAtoms.length > 0 ? pocketAtoms : data.parsed.proteinAtoms.slice(0, 400);
    appendSelectableAtoms(receptorSelectableSource, AtomSourceKind.Receptor);
    appendSelectableAtoms(activeLigandAtoms, AtomSourceKind.Ligand);
    data.parsed.ligandAtoms.forEach((a, idx) => {
      selectableAtoms.push({
        atom_key: `crystal_ligand:${a.chain}:${a.resSeq}:${a.name}:${idx}`,
        label: `Crystal · ${a.resName} ${a.chain}:${a.resSeq}.${a.name}`,
        source: AtomSourceKind.CrystalLigand,
        chain: a.chain,
        res_seq: a.resSeq,
        res_name: a.resName,
        atom_name: a.name,
        elem: a.elem,
        coords: [Number(a.x.toFixed(3)), Number(a.y.toFixed(3)), Number(a.z.toFixed(3))],
      });
    });
    appendSelectableAtoms(data.parsed.metalAtoms, AtomSourceKind.Metal);

    return {
      complex_id: data.entry.id,
      total_residues: totalResidues,
      pocket_residue_count: pocketResidueCount,
      chains,
      selectable_atoms: selectableAtoms,
    };
  }

  async getInteractionDiagram2d(id, options = {}) {
    const resolvedLigandId = options?.ligandId ?? options?.ligand_id ?? null;
    const resolvedCoords = options?.centeredCoords ?? options?.centeredLigandCoords ?? null;
    const data = await this._ensureComplexData(id);
    const activeLigandAtoms = this._resolveActiveLigandAtoms(data, resolvedLigandId, resolvedCoords);
    const interactions = await this.analyzeInteractions(id, resolvedCoords, resolvedLigandId);
    const stored = resolvedLigandId ? this._ligands.get(String(resolvedLigandId)) : null;
    const ligandMeta = stored
      ? {
          ligandRes: stored.item.name.slice(0, 6).toUpperCase(),
          ligandName: stored.item.name,
        }
      : {
          ligandRes: data.parsed.ligandRes || 'LIG',
          ligandName: data.entry.title || data.parsed.ligandRes || 'LIG',
        };
    return buildFallbackInteractionDiagram2d(data, activeLigandAtoms, interactions, ligandMeta);
  }

  async measureGeometry(req) {
    const normalized = normalizeMeasureGeometryRequest(req);
    validateMeasureGeometryRequestClient(normalized);

    const data = await this._ensureComplexData(normalized.complex_id);
    const activeLigandAtoms = this._resolveActiveLigandAtoms(
      data,
      normalized.ligand_id,
      normalized.centered_ligand_coords
    );

    const resolved = normalized.atoms.map((sel, idx) =>
      this._resolveMeasurementAtom(sel, idx, data, activeLigandAtoms)
    );

    let value;
    let unit;
    let label;

    if (normalized.kind === MeasurementKind.Distance) {
      const [a, b] = resolved;
      const dist = Math.hypot(
        b.coords[0] - a.coords[0],
        b.coords[1] - a.coords[1],
        b.coords[2] - a.coords[2]
      );
      if (!Number.isFinite(dist) || dist <= 1e-6) {
        throw new KiteStudioError({
          code: KiteErrorCode.InvalidMeasurement,
          message: 'Degenerate zero-length vector between selected atoms for distance measurement',
          field: 'atoms',
        });
      }
      value = Number(dist.toFixed(3));
      unit = 'Å';
      label = `${dist.toFixed(2)} Å`;
    } else {
      const [a, b, c] = resolved;
      const bax = a.coords[0] - b.coords[0];
      const bay = a.coords[1] - b.coords[1];
      const baz = a.coords[2] - b.coords[2];
      const bcx = c.coords[0] - b.coords[0];
      const bcy = c.coords[1] - b.coords[1];
      const bcz = c.coords[2] - b.coords[2];
      const lenBA = Math.hypot(bax, bay, baz);
      const lenBC = Math.hypot(bcx, bcy, bcz);
      if (!Number.isFinite(lenBA) || !Number.isFinite(lenBC) || lenBA <= 1e-5 || lenBC <= 1e-5) {
        throw new KiteStudioError({
          code: KiteErrorCode.InvalidMeasurement,
          message: 'Degenerate zero-length bond vector for angle measurement',
          field: 'atoms',
        });
      }
      const cosTheta = Math.max(-1, Math.min(1, (bax * bcx + bay * bcy + baz * bcz) / (lenBA * lenBC)));
      const deg = (Math.acos(cosTheta) * 180) / Math.PI;
      value = Number(deg.toFixed(2));
      unit = '°';
      label = `${deg.toFixed(1)}°`;
    }

    const prefix = normalized.kind === MeasurementKind.Angle ? 'ang' : 'dist';
    const sig = resolved
      .map((r) => `${r.label}@${r.coords.map((v) => v.toFixed(3)).join(',')}`)
      .join('|');
    const measurement_id = `${prefix}_${fnv1aHex(`${data.entry.id}:${sig}`).slice(2)}`;

    return {
      measurement_id,
      kind: normalized.kind,
      value,
      unit,
      label,
      atoms: resolved,
    };
  }

  async superposeComplexes(req) {
    const normalized = normalizeSuperposeRequest(req);
    validateSuperposeRequestClient(normalized);
    throw new KiteStudioError({
      code: KiteErrorCode.InternalError,
      message:
        'Structural superposition requires the Rust backend (Tauri desktop or kite-studiod)',
      field: 'superpose',
    });
  }

  async runDockingJob(spec, _options = {}) {
    const normalized = normalizeDockingSpec(spec);
    validateDockingSpecClient(normalized);
    await this._ensurePdb(normalized.complex_id);
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message:
        'External KITE Apex (`kite`) CLI binary is required for docking; run inside the KITE Studio desktop shell or connect kite-studiod.',
      field: 'execution.kite_bin_path',
    });
  }

  async runBatchDocking(spec) {
    const normalized = normalizeBatchDockingSpec(spec);
    validateBatchDockingSpecClient(normalized);
    await this._ensurePdb(normalized.complex_id);
    for (const lid of normalized.ligand_ids) {
      if (!this._ligands.has(lid)) {
        throw new KiteStudioError({
          code: KiteErrorCode.LigandNotFound,
          message: `Ligand "${lid}" not found in session library`,
          field: 'ligand_ids',
        });
      }
    }
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message:
        'External KITE Apex (`kite`) CLI binary is required for batch virtual screening; run inside the KITE Studio desktop shell or connect kite-studiod.',
      field: 'execution.kite_bin_path',
    });
  }

  async resolveCampaign(spec) {
    const normalized = normalizeMultiProteinBatchSpec(spec);
    const errors = [];
    const warnings = [];
    const targets = [];
    const unionLigs = new Set();
    let duplicateRemoved = 0;
    const unusedSetIds = [];
    const camp = normalized.campaign || null;
    const enforceApo = Boolean(camp?.enforce_explicit_apo_box);
    const hasCampAssignments = Boolean(
      camp && ((camp.assignments && camp.assignments.length > 0) || (camp.ligand_sets && camp.ligand_sets.length > 0))
    );

    const assignedByTarget = new Map();
    if (camp) {
      const setMap = new Map((camp.ligand_sets || []).map((s) => [s.set_id, s]));
      const grpMap = new Map((camp.protein_groups || []).map((g) => [g.group_id, g]));
      const targetUpperSet = new Set(normalized.targets.map((t) => t.complex_id.toUpperCase()));
      const usedSets = new Set();
      const seenPairs = new Set();
      for (const a of camp.assignments || []) {
        const lset = setMap.get(a.set_id);
        if (!lset) {
          errors.push({
            code: 'CAMPAIGN_UNRESOLVED_SET',
            severity: 'error',
            complex_id: null,
            set_id: a.set_id,
            message: `Assignment references unknown ligand set '${a.set_id}'.`,
          });
          continue;
        }
        let targetNorms = [];
        if (a.targets?.kind === 'all_targets') {
          targetNorms = normalized.targets.map((t) => t.complex_id.toUpperCase());
        } else if (a.targets?.kind === 'protein_group') {
          const grp = grpMap.get(a.targets.group_id);
          if (!grp) {
            errors.push({
              code: 'CAMPAIGN_UNRESOLVED_SET',
              severity: 'error',
              complex_id: null,
              set_id: a.set_id,
              message: `Unknown protein group '${a.targets.group_id}'.`,
            });
          } else {
            targetNorms = (grp.complex_ids || [])
              .map((c) => String(c).toUpperCase())
              .filter((c) => targetUpperSet.has(c));
          }
        } else if (a.targets?.kind === 'complex_ids') {
          targetNorms = (a.targets.complex_ids || [])
            .map((c) => String(c).toUpperCase())
            .filter((c) => targetUpperSet.has(c));
        }
        if (targetNorms.length > 0) usedSets.add(a.set_id);
        for (const tn of targetNorms) {
          if (!assignedByTarget.has(tn)) assignedByTarget.set(tn, []);
          const arr = assignedByTarget.get(tn);
          for (const lid of lset.ligand_ids || []) {
            if (!this._ligands.has(lid)) {
              errors.push({
                code: 'LIGAND_NOT_FOUND',
                severity: 'error',
                complex_id: tn,
                set_id: a.set_id,
                message: `Ligand '${lid}' not found in session library.`,
              });
              continue;
            }
            const key = `${tn}::${lid}`;
            if (seenPairs.has(key)) duplicateRemoved += 1;
            else {
              seenPairs.add(key);
              arr.push(lid);
            }
          }
        }
      }
      for (const ls of camp.ligand_sets || []) {
        if (!usedSets.has(ls.set_id)) {
          unusedSetIds.push(ls.set_id);
          warnings.push({
            code: 'CAMPAIGN_UNUSED_SET',
            severity: 'warning',
            complex_id: null,
            set_id: ls.set_id,
            message: `Ligand set '${ls.name}' is not assigned to any target.`,
          });
        }
      }
    }

    const fallbackLigs =
      normalized.ligand_ids.length > 0
        ? normalized.ligand_ids
        : !hasCampAssignments
          ? Array.from(this._ligands.keys())
          : [];

    for (const t of normalized.targets) {
      const parsed = await this._ensurePdb(t.complex_id).catch(() => null);
      if (!parsed) {
        errors.push({
          code: 'COMPLEX_NOT_FOUND',
          severity: 'error',
          complex_id: t.complex_id,
          set_id: null,
          message: `Complex '${t.complex_id}' not found.`,
        });
        continue;
      }
      const parsedMol = parsed.pdbText ? parsePdbForFallback(parsed.pdbText, parsed.entry?.ligand_res) : null;
      const hasCrystal = Boolean(
        (parsedMol && Array.isArray(parsedMol.ligandAtoms) && parsedMol.ligandAtoms.length > 0) ||
          Number(parsed.entry?.ligand_atom_count || 0) > 0
      );
      const mode = String(t.box_mode || 'auto').toLowerCase();
      const reviewReasons = [];
      let gb = t.grid_box || { center: [0, 0, 0], size: [20, 20, 20], padding_angstrom: 4.0 };
      let boxSource = t.grid_box ? 'custom' : mode === 'blind' ? 'blind' : 'auto_ligand';
      if (!t.grid_box && mode !== 'blind' && !hasCrystal) {
        if (enforceApo) {
          boxSource = 'apo_unconfirmed';
          reviewReasons.push('Apo protein: confirm Custom 3D Box or Blind mode');
          errors.push({
            code: 'CAMPAIGN_APO_BLIND_UNCONFIRMED',
            severity: 'error',
            complex_id: t.complex_id,
            set_id: null,
            message: `Apo protein '${t.complex_id}' has no crystal ligand; choose Custom Box or Blind.`,
          });
        } else {
          boxSource = 'blind_fallback';
        }
      }
      const vol = (gb.size?.[0] || 20) * (gb.size?.[1] || 20) * (gb.size?.[2] || 20);
      const normUpper = t.complex_id.toUpperCase();
      const ligList =
        Array.isArray(t.ligand_ids) && t.ligand_ids.length > 0
          ? t.ligand_ids
          : hasCampAssignments
            ? assignedByTarget.get(normUpper) || []
            : fallbackLigs;
      if (ligList.length === 0) {
        reviewReasons.push('0 assigned ligands');
        errors.push({
          code: 'CAMPAIGN_EMPTY_TARGET',
          severity: 'error',
          complex_id: t.complex_id,
          set_id: null,
          message: `Target '${t.complex_id}' has 0 assigned ligands.`,
        });
      }
      for (const lid of ligList) unionLigs.add(lid);
      targets.push({
        complex_id: t.complex_id,
        title: parsed.title || t.complex_id,
        has_crystal_ligand: hasCrystal,
        box_mode: t.grid_box ? 'custom' : mode,
        box_source: boxSource,
        grid_box: gb,
        box_volume_a3: vol,
        ligand_ids: [...ligList],
        prep_differs_from_global: Boolean(t.prep),
        needs_review: reviewReasons.length > 0,
        review_reasons: reviewReasons,
      });
    }

    const totalPairs = targets.reduce((acc, t) => acc + t.ligand_ids.length, 0);
    return {
      campaign_id: camp?.campaign_id || '',
      campaign_sha256: fnv1a32(new TextEncoder().encode(JSON.stringify(normalized)))
        .toString(16)
        .padStart(8, '0'),
      targets,
      unique_ligand_ids: Array.from(unionLigs),
      total_targets: targets.length,
      total_unique_ligands: unionLigs.size,
      total_pairs: totalPairs,
      duplicate_assignments_removed: duplicateRemoved,
      unused_set_ids: unusedSetIds,
      review_target_count: targets.filter((t) => t.needs_review).length,
      errors,
      warnings,
      ready: errors.length === 0 && targets.length > 0 && totalPairs > 0,
    };
  }

  async pickCampaignOutputDir() {
    return null;
  }

  async openOutputFolder() {
    return false;
  }

  async exportCampaignBundle() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message: 'Campaign output folder export requires KITE Studio Desktop or local daemon.',
      field: 'output',
    });
  }

  async writeCampaignBundleArtifact() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message: 'Campaign bundle artifact writing requires KITE Studio Desktop or local daemon.',
      field: 'output',
    });
  }

  async runMultiProteinBatchDocking(spec) {
    const normalized = normalizeMultiProteinBatchSpec(spec);
    validateMultiProteinBatchSpecClient(normalized);
    for (const target of normalized.targets) {
      await this._ensurePdb(target.complex_id);
      if (Array.isArray(target.ligand_ids)) {
        for (const lid of target.ligand_ids) {
          if (!this._ligands.has(lid)) {
            throw new KiteStudioError({
              code: KiteErrorCode.LigandNotFound,
              message: `Ligand "${lid}" for target "${target.complex_id}" not found in session library`,
              field: 'targets',
            });
          }
        }
      }
    }
    for (const lid of normalized.ligand_ids) {
      if (!this._ligands.has(lid)) {
        throw new KiteStudioError({
          code: KiteErrorCode.LigandNotFound,
          message: `Ligand "${lid}" not found in session library`,
          field: 'ligand_ids',
        });
      }
    }
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message:
        'External KITE Apex (`kite`) CLI binary is required for multi-protein matrix docking; run inside the KITE Studio desktop shell or connect kite-studiod.',
      field: 'execution.kite_bin_path',
    });
  }

  async getMultiProteinReport(matrixId) {
    throw new KiteStudioError({
      code: KiteErrorCode.BatchNotFound,
      message: `Multi-protein matrix report "${matrixId}" not found`,
      field: 'matrix_id',
    });
  }

  async exportMultiProteinResults(matrixId) {
    throw new KiteStudioError({
      code: KiteErrorCode.BatchNotFound,
      message: `Multi-protein matrix report "${matrixId}" not found`,
      field: 'matrix_id',
    });
  }

  async runApexDoctor() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message: 'External `kite` CLI binary is required to run `kite doctor`.',
      field: 'execution.kite_bin_path',
    });
  }

  async runApexCalibrate() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message: 'External `kite` CLI binary is required to run `kite calibrate`.',
      field: 'execution.kite_bin_path',
    });
  }

  async runApexScore() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message: 'External `kite` CLI binary is required to run `kite score`.',
      field: 'execution.kite_bin_path',
    });
  }

  async runApexTypeRaw() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message: 'External `kite` CLI binary is required to run `kite type-raw`.',
      field: 'execution.kite_bin_path',
    });
  }

  async runApexVerifyScores() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message: 'External `kite` CLI binary is required to run `kite verify-scores`.',
      field: 'execution.kite_bin_path',
    });
  }

  async runApexRescore() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message:
        'External `kite` Affinity binary is required for Boltz-2 GPU rescoring (`kite rescore`). Run inside the Desktop shell or connect `kite-studiod`.',
      field: 'affinity',
    });
  }

  async runBatchRescoreTop() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message:
        'External `kite` Affinity binary is required for Stage B Top-N GPU rescoring. Run inside the Desktop shell or connect `kite-studiod`.',
      field: 'affinity',
    });
  }

  async runUniversalScoreBatch() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message:
        'External `kite` Affinity binary is required for `score-batch`. Run inside the Desktop shell or connect `kite-studiod`.',
      field: 'affinity',
    });
  }

  async runExternalDockerAffinity() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message:
        'External `kite` Affinity binary (`run-docker`) requires the Desktop shell or `kite-studiod`.',
      field: 'affinity',
    });
  }

  async runApexSupport() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message:
        'External `kite-apex-plus-aff` binary (`apex-support`) requires the Desktop shell or `kite-studiod`.',
      field: 'affinity',
    });
  }

  async evaluateAffinityBenchmark() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnsupportedFormat,
      message:
        'Affinity statistical validation requires the Desktop shell or `kite-studiod`.',
      field: 'affinity',
    });
  }

  async comparePoses(req = {}) {
    const complexId = String(req?.complex_id || req?.complexId || '').trim() || '2HYY';
    const data = await this._ensureComplexData(complexId);
    const ligandId = req?.ligand_id ?? req?.ligandId ?? null;
    const rawCands = Array.isArray(req?.candidates) ? req.candidates : [];

    const resolveCandAtoms = (cand) => {
      if (cand?.is_crystal) {
        return data.parsed.ligandAtoms;
      }
      const rawCoords = cand?.centered_coords ?? cand?.centeredCoords;
      if (rawCoords) {
        const coords = normalizeCoordsArg(rawCoords);
        const base =
          ligandId && this._ligands.get(ligandId)?.atoms?.length
            ? this._ligands.get(ligandId).atoms
            : data.parsed.ligandAtoms;
        if (
          coords &&
          base.length > 0 &&
          coords.length >= base.length * 3 &&
          coords.every((v) => Number.isFinite(v))
        ) {
          return base.map((a, idx) => ({
            ...a,
            x: coords[idx * 3] + data.parsed.centroid[0],
            y: coords[idx * 3 + 1] + data.parsed.centroid[1],
            z: coords[idx * 3 + 2] + data.parsed.centroid[2],
          }));
        }
        throw new KiteStudioError({
          code: KiteErrorCode.InvalidDockingConfig,
          message: `Invalid centered_coords for comparison candidate "${cand?.label || 'pose'}"`,
          field: 'candidates',
        });
      }
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: `Static fallback comparePoses requires centered_coords for non-crystal candidate (pose_id=${cand?.pose_id ?? 'none'}); use desktop shell or kite-studiod for stored runs.`,
        field: 'candidates',
      });
    };

    const inputs =
      rawCands.length > 0
        ? rawCands
        : data.parsed.ligandAtoms.length > 0
          ? [{ label: 'Crystal Reference', role: 'crystal_reference', is_crystal: true }]
          : [];

    if (inputs.length === 0) {
      return {
        complex_id: data.entry.id,
        run_id: req?.run_id ?? null,
        cutoff_schema: 'kite-ifp-v2',
        candidates: [],
        pairwise: [],
        residue_matrix: [],
      };
    }

    const perCandData = inputs.map((cand, candidate_index) => {
      const atoms = resolveCandAtoms(cand);
      const report = computeFallbackInteractions(data.parsed, null, atoms, data.parsed.centroid);
      const rows = Array.isArray(report) ? report : report?.interactions || [];
      const ifpSet = new Set();
      const resMap = new Map();
      let hbondCount = 0;

      for (const row of rows) {
        if (row.kind === 'HydrogenBond') hbondCount++;
        const resKey = `${row.chain}:${row.res_seq}`;
        ifpSet.add(`${resKey}:${row.kind}`);
        if (!resMap.has(resKey)) {
          resMap.set(resKey, {
            chain: row.chain,
            res_seq: row.res_seq,
            ins_code: '',
            res_name: row.res_name,
            kinds: new Set(),
          });
        }
        resMap.get(resKey).kinds.add(row.kind);
      }

      const role = cand.role || (cand.is_crystal ? 'crystal_reference' : 'pose');
      const label = cand.label || (cand.is_crystal ? 'Crystal Reference' : `Pose #${cand.pose_id ?? candidate_index + 1}`);
      return {
        atoms,
        ifpSet,
        resMap,
        summary: {
          candidate_index,
          label,
          roles: [role],
          pose_id: cand.pose_id ?? null,
          is_crystal: Boolean(cand.is_crystal),
          source_engine: cand.is_crystal ? 'Crystal' : String(cand.source_engine || 'static'),
          cnn_rank: cand.cnn_rank ?? null,
          cnn_score: cand.cnn_score ?? null,
          affinity_rank: cand.affinity_rank ?? null,
          s_rank: cand.s_rank ?? null,
          est_pk: cand.est_pk ?? null,
          p_bind: cand.p_bind ?? null,
          crystal_rmsd_angstrom: null,
          total_contacts: rows.length,
          hbond_count: hbondCount,
        },
      };
    });

    const coordRmsd = (aAtoms, bAtoms) => {
      const n = Math.min(aAtoms.length, bAtoms.length);
      if (n === 0) return 0;
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const dx = aAtoms[i].x - bAtoms[i].x;
        const dy = aAtoms[i].y - bAtoms[i].y;
        const dz = aAtoms[i].z - bAtoms[i].z;
        sum += dx * dx + dy * dy + dz * dz;
      }
      return Number(Math.sqrt(sum / n).toFixed(3));
    };

    const crystalCand = perCandData.find((c) => c.summary.is_crystal);
    if (crystalCand) {
      for (const c of perCandData) {
        c.summary.crystal_rmsd_angstrom = c.summary.is_crystal
          ? 0.0
          : coordRmsd(c.atoms, crystalCand.atoms);
      }
    }

    const pairwise = [];
    for (let i = 0; i < perCandData.length; i++) {
      for (let j = 0; j < perCandData.length; j++) {
        const a = perCandData[i];
        const b = perCandData[j];
        const rmsd = i === j ? 0.0 : coordRmsd(a.atoms, b.atoms);
        let shared = 0;
        for (const k of a.ifpSet) {
          if (b.ifpSet.has(k)) shared++;
        }
        const union = a.ifpSet.size + b.ifpSet.size - shared;
        pairwise.push({
          cand_a: i,
          cand_b: j,
          sym_rmsd_angstrom: i === j ? 0.0 : null,
          raw_rmsd_angstrom: rmsd,
          ifp_tanimoto: union === 0 ? null : Number((shared / union).toFixed(4)),
          shared_contacts: shared,
          unique_a: a.ifpSet.size - shared,
          unique_b: b.ifpSet.size - shared,
        });
      }
    }

    const allRes = new Map();
    for (const c of perCandData) {
      for (const [key, entry] of c.resMap.entries()) {
        if (!allRes.has(key)) {
          allRes.set(key, {
            chain: entry.chain,
            res_seq: entry.res_seq,
            ins_code: entry.ins_code,
            res_name: entry.res_name,
          });
        }
      }
    }
    const sortedRes = [...allRes.entries()].sort(([, a], [, b]) => {
      if (a.chain !== b.chain) return a.chain.localeCompare(b.chain);
      if (a.res_seq !== b.res_seq) return a.res_seq - b.res_seq;
      return a.res_name.localeCompare(b.res_name);
    });

    const residue_matrix = sortedRes.map(([key, meta]) => {
      const cells = perCandData.map((c) => [...(c.resMap.get(key)?.kinds || [])].sort());
      const nonEmpty = cells.filter((k) => k.length > 0);
      const is_conserved = perCandData.length > 0 && nonEmpty.length === perCandData.length;
      return {
        chain: meta.chain,
        res_seq: meta.res_seq,
        ins_code: meta.ins_code,
        res_name: meta.res_name,
        cells,
        is_conserved,
      };
    });

    return {
      complex_id: data.entry.id,
      run_id: req?.run_id ?? null,
      cutoff_schema: 'kite-ifp-v2',
      candidates: perCandData.map((c) => c.summary),
      pairwise,
      residue_matrix,
    };
  }

  async getApexCitations() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message: 'External `kite` CLI binary is required to run `kite cite`.',
      field: 'execution.kite_bin_path',
    });
  }

  async getApexLicenses() {
    throw new KiteStudioError({
      code: KiteErrorCode.UnavailableKiteBinary,
      message: 'External `kite` CLI binary is required to run `kite licenses`.',
      field: 'execution.kite_bin_path',
    });
  }

  async cancelBatchDocking(batchId = null) {
    if (batchId) {
      if (this._batchCancels.has(batchId)) {
        this._batchCancels.set(batchId, true);
        return true;
      }
      return false;
    }
    this._cancelAllBatches = true;
    for (const k of this._batchCancels.keys()) {
      this._batchCancels.set(k, true);
    }
    return this._batchCancels.size > 0;
  }

  async getBatchReport(batchId) {
    const report = this._batchReports.get(String(batchId || ''));
    if (!report) {
      throw new KiteStudioError({
        code: KiteErrorCode.BatchNotFound,
        message: `Batch report "${batchId}" not found`,
        field: 'batch_id',
      });
    }
    return report;
  }

  async exportBatchResults(batchId, format = BatchExportFormat.Csv) {
    const fmt = normalizeExportFormat(format);
    const report = await this.getBatchReport(batchId);
    const bytes =
      fmt === BatchExportFormat.Xlsx
        ? buildXlsxBytes(report)
        : fmt === BatchExportFormat.AffinityCsv
          ? buildAffinityCsvBytes(report)
          : buildCsvBytes(report);
    return {
      filename: exportFilename(report.batch_id, fmt),
      mimeType: exportMimeType(fmt),
      bytes,
    };
  }

  async saveExportedFile() {
    return null;
  }

  async computeMolecularSurface() {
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
    return null;
  }

  async getBlenderCapabilities() {
    return {
      available: false,
      resolved_path: null,
      version: null,
      candidates: [],
      env_override_set: false,
    };
  }

  async stageBlenderScene() {
    throw new KiteStudioError({
      code: KiteErrorCode.ExternalBinaryFailed,
      message:
        'External Blender rendering requires KITE Studio Desktop or a local kite-studiod backend.',
      field: 'blender_bin_path',
    });
  }

  async runBlenderRender() {
    throw new KiteStudioError({
      code: KiteErrorCode.ExternalBinaryFailed,
      message:
        'External Blender rendering requires KITE Studio Desktop or a local kite-studiod backend.',
      field: 'blender_bin_path',
    });
  }

  async getBlenderRenderPng() {
    throw new KiteStudioError({
      code: KiteErrorCode.ExternalBinaryFailed,
      message:
        'External Blender rendering requires KITE Studio Desktop or a local kite-studiod backend.',
      field: 'blender_bin_path',
    });
  }

  async cancelBlenderRender() {
    return false;
  }

  async renderLiveBlenderFrame() {
    throw new KiteStudioError({
      code: KiteErrorCode.ExternalBinaryFailed,
      message:
        'Live Blender rendering requires KITE Studio Desktop or a local kite-studiod backend.',
      field: 'blender_bin_path',
    });
  }

  async stopLiveBlenderWorker() {
    return false;
  }

  async acknowledgeBlenderIntro() {
    return 0;
  }

  async getBlenderBridgeScript() {
    return null;
  }

  async openExternalUrl(url) {
    const href = String(url || '').trim();
    if (!isAllowedExternalUrl(href)) return false;
    globalThis.open?.(href, '_blank', 'noopener,noreferrer');
    return true;
  }

  async openBlenderRenderWindow() {
    return false;
  }

  async updateBlenderRenderWindow() {}

  async getBlenderViewerState() {
    return { status: 'idle' };
  }

  async openBlenderBlendFile() {
    throw new KiteStudioError({
      code: KiteErrorCode.ExternalBinaryFailed,
      message: 'External Blender integration requires the KITE Studio desktop shell.',
      field: 'blender_bin_path',
    });
  }

  async listMdSessions() {
    return [];
  }

  async closeMdSession() {
    return false;
  }

  async openMdSession() {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMdInput,
      message: 'MD trajectory analysis requires the Rust backend (Tauri desktop or kite-studiod)',
      field: 'md',
    });
  }

  async uploadMdSession() {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMdInput,
      message: 'MD trajectory analysis requires the Rust backend (Tauri desktop or kite-studiod)',
      field: 'md',
    });
  }

  async getMdTopologyPdb() {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMdInput,
      message: 'MD trajectory analysis requires the Rust backend (Tauri desktop or kite-studiod)',
      field: 'md',
    });
  }

  async getMdFrame() {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMdInput,
      message: 'MD trajectory analysis requires the Rust backend (Tauri desktop or kite-studiod)',
      field: 'md',
    });
  }

  async analyzeMdTrajectory() {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMdInput,
      message: 'MD trajectory analysis requires the Rust backend (Tauri desktop or kite-studiod)',
      field: 'md',
    });
  }

  async exportMdCsv() {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMdInput,
      message: 'MD trajectory analysis requires the Rust backend (Tauri desktop or kite-studiod)',
      field: 'md',
    });
  }

  async snapshotMdFrameToComplex() {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMdInput,
      message: 'MD trajectory analysis requires the Rust backend (Tauri desktop or kite-studiod)',
      field: 'md',
    });
  }

  async benchBinaryRoundTrip(sizeBytes = 4194304) {
    const raw = new Uint8Array(sizeBytes);
    for (let i = 0; i < sizeBytes; i += 64) {
      raw[i] = (i * 13 + 7) & 0xff;
    }
    const t0 = performance.now();
    const frame = encodeKiteFrame({
      kind: FrameKind.BenchBlob,
      requestId: nextRequestId(),
      elementCount: sizeBytes,
      payload: raw,
    });
    const decoded = decodeKiteFrame(frame.buffer, { verifyChecksum: true });
    const roundTripMs = performance.now() - t0;
    const mib = frame.byteLength / (1024 * 1024);

    return {
      transport: this.kind,
      sizeBytes,
      transferBytes: frame.byteLength,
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
    if (this._activeTimer) {
      clearInterval(this._activeTimer);
      this._activeTimer = null;
    }
    const { entry, pdbText } = await this._ensurePdb(id);
    const parsed = parsePdbForFallback(pdbText, entry.ligand_res);
    const seed = new Float32Array(parsed.ligandAtoms.length * 3);
    const [cx, cy, cz] = parsed.centroid;
    parsed.ligandAtoms.forEach((a, i) => {
      seed[i * 3] = a.x - cx;
      seed[i * 3 + 1] = a.y - cy;
      seed[i * 3 + 2] = a.z - cz;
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
      (err) => options.onError?.(err)
    );
    dispatcher.setTargetCount(count);

    let poseId = 0;
    let stopped = false;

    const emitNext = () => {
      if (stopped || poseId >= count) {
        if (this._activeTimer) {
          clearInterval(this._activeTimer);
          this._activeTimer = null;
        }
        return;
      }

      const phase = poseId * 0.24;
      const coords = new Float32Array(seed.length);
      const atomCount = seed.length / 3;
      const angle = Math.sin(phase) * 0.14;
      const cosA = Math.cos(angle), sinA = Math.sin(angle);
      const dxShift = Math.sin(phase * 0.7) * 0.45;
      const dyShift = Math.cos(phase * 0.9) * 0.35;
      const dzShift = Math.sin(phase * 0.5) * 0.30;

      for (let i = 0; i < atomCount; i++) {
        const rx = seed[i * 3];
        const ry = seed[i * 3 + 1];
        const rz = seed[i * 3 + 2];
        coords[i * 3] = (rx * cosA - rz * sinA) + dxShift;
        coords[i * 3 + 1] = ry + dyShift;
        coords[i * 3 + 2] = (rx * sinA + rz * cosA) + dzShift;
      }

      const scoreKcal = -9.4 - Math.cos(phase) * 0.85;
      const payload = encodePosePayload({ runId, poseId: poseId + 1, scoreKcal, coords });
      const frame = encodeKiteFrame({
        kind: FrameKind.PoseFrame,
        requestId: BigInt(poseId + 1),
        elementCount: atomCount,
        payload,
      });

      const decoded = decodeKiteFrame(frame.buffer, { verifyChecksum: true });
      const pose = decodePosePayload(decoded.payloadBytes);
      dispatcher.push({
        ...pose,
        checksumOk: decoded.header.checksumOk,
        transferBytes: frame.byteLength,
        receivedAt: performance.now(),
      });
      poseId++;
    };

    emitNext();
    this._activeTimer = setInterval(emitNext, 33);

    return {
      runId,
      stop: () => {
        if (stopped) return;
        stopped = true;
        if (this._activeTimer) {
          clearInterval(this._activeTimer);
          this._activeTimer = null;
        }
        dispatcher.stop();
        resolveDone(dispatcher.getStats());
      },
      donePromise,
      getStats: () => dispatcher.getStats(),
    };
  }
}
