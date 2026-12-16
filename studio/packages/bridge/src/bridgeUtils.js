import {
  FrameKind,
  decodeKiteFrame,
  fnv1a32,
} from './proto.js';
import {
  BatchExportFormat,
  KiteErrorCode,
  KiteStudioError,
  LigandFormat,
  ReceptorFormat,
} from './dockingConfig.js';

const textDecoder = new TextDecoder('utf-8');

const ALLOWED_EXTERNAL_URL_PREFIXES = [
  'https://fund.blender.org',
  'https://www.blender.org',
  'https://blender.org',
  'https://docs.blender.org',
  'https://github.com/zduzgun/kite-suite',
];

function isAllowedExternalUrl(rawUrl) {
  const href = String(rawUrl || '').trim();
  if (!href.startsWith('https://') || /[\s\u0000-\u001f@]/.test(href)) {
    return false;
  }
  return ALLOWED_EXTERNAL_URL_PREFIXES.some((prefix) => {
    if (!href.startsWith(prefix)) return false;
    const next = href.slice(prefix.length);
    return next === '' || next[0] === '/' || next[0] === '?' || next[0] === '#';
  });
}

const STATIC_COMPLEXES = [
  {
    id: '2HYY',
    title: 'Human ABL1 Kinase + Imatinib (2HYY)',
    ligand_res: 'STI',
    file: './data/2HYY.pdb',
  },
  {
    id: '3HTB',
    title: 'T4 Lysozyme L99A + 2-Propylphenol (3HTB)',
    ligand_res: 'JZ4',
    file: './data/3HTB.pdb',
  },
  {
    id: '4DFR',
    title: 'E. coli DHFR + Methotrexate (4DFR)',
    ligand_res: 'MTX',
    file: './data/4DFR.pdb',
  },
];

const METAL_COFACTORS = new Set(['ZN', 'MG', 'FE', 'CU', 'CA', 'MN', 'HEM', 'CO', 'NI']);

const SOLVENT_RESIDUES = new Set([
  'HOH', 'DOD', 'WAT', 'SO4', 'PO4', 'BME', 'GOL', 'EDO', 'PEG', 'ACT',
  'CL', 'NA', 'MG', 'ZN', 'CA', 'FE', 'K', 'BR', 'IOD', 'DMS', 'MPD',
  'TRS', 'MES', 'ACE', 'NH2',
]);

const ATOMIC_WEIGHTS = {
  H: 1.008, C: 12.011, N: 14.007, O: 15.999, F: 18.998, P: 30.974,
  S: 32.06, CL: 35.45, BR: 79.904, I: 126.904, B: 10.81, SI: 28.085,
};

const AA3_TO_1 = Object.freeze({
  ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C',
  GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H', ILE: 'I',
  LEU: 'L', LYS: 'K', MET: 'M', PHE: 'F', PRO: 'P',
  SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V',
  SEC: 'U', PYL: 'O',
  HID: 'H', HIE: 'H', HIP: 'H', HSD: 'H', HSE: 'H', HSP: 'H',
  CYX: 'C', CYM: 'C', ASH: 'D', GLH: 'E', LYN: 'K', MSE: 'M',
  DA: 'A', DC: 'C', DG: 'G', DT: 'T', DU: 'U',
  A: 'A', C: 'C', G: 'G', U: 'U',
});

function fnv1aHex(str) {
  const bytes = new TextEncoder().encode(String(str ?? ''));
  return `0x${fnv1a32(bytes).toString(16).padStart(8, '0')}`;
}

function normalizeExportFormat(format) {
  const fmt = String(format ?? BatchExportFormat.Csv).trim().toLowerCase();
  if (fmt === 'affinity-csv' || fmt === 'affinitycsv' || fmt === BatchExportFormat.AffinityCsv) {
    return BatchExportFormat.AffinityCsv;
  }
  if (fmt === BatchExportFormat.Csv || fmt === BatchExportFormat.Xlsx) {
    return fmt;
  }
  throw new KiteStudioError({
    code: KiteErrorCode.UnsupportedFormat,
    message: `Unsupported export format "${format}"`,
    field: 'format',
  });
}

function exportFilename(batchId, format) {
  const fmt = normalizeExportFormat(format);
  return fmt === BatchExportFormat.AffinityCsv
    ? `${batchId}_affinity_screening.csv`
    : `${batchId}_screening.${fmt}`;
}

function exportMultiProteinFilename(matrixId, format) {
  const fmt = normalizeExportFormat(format);
  return fmt === BatchExportFormat.Xlsx
    ? `${matrixId}_selectivity_matrix.xlsx`
    : `${matrixId}_selectivity_matrix.csv`;
}

function exportMimeType(format) {
  return format === BatchExportFormat.Xlsx
    ? 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    : 'text/csv; charset=utf-8';
}

function toCoordTriples(coords) {
  if (!coords) return null;
  if (Array.isArray(coords) && coords.length > 0 && Array.isArray(coords[0])) {
    return coords.map((p) => [Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0]);
  }
  const len = coords.length || 0;
  if (len === 0 || len % 3 !== 0) return null;
  const out = [];
  for (let i = 0; i < len; i += 3) {
    out.push([Number(coords[i]) || 0, Number(coords[i + 1]) || 0, Number(coords[i + 2]) || 0]);
  }
  return out.length > 0 ? out : null;
}

export function normalizeMolecularSurfaceRequest(req = {}) {
  const complexId = String(req.complex_id ?? req.complexId ?? '').trim();
  const rawScope = String(req.scope ?? 'receptor').trim().toLowerCase();
  const scope = rawScope === 'ligand' ? 'ligand' : 'receptor';
  const rawMode = String(req.mode ?? 'ses').trim().toLowerCase();
  const mode = ['ses', 'sas', 'vdw'].includes(rawMode) ? rawMode : 'ses';
  const rawProbe = Number(req.probe_radius ?? req.probeRadius ?? 1.4);
  const probe_radius = Number.isFinite(rawProbe) ? Math.min(3.0, Math.max(0.0, rawProbe)) : 1.4;
  const rawRes = Number(req.resolution ?? 0.35);
  const resolution = Number.isFinite(rawRes) ? Math.min(1.0, Math.max(0.20, rawRes)) : 0.35;
  const rawChains = Array.isArray(req.chains) && req.chains.length > 0
    ? req.chains.map((c) => String(c).trim()).filter(Boolean)
    : null;
  const rawCarve = String(req.carve_mode ?? req.carveMode ?? 'none').trim().toLowerCase();
  const carve_mode = rawCarve === 'preset' ? 'preset' : 'none';
  const centered_ligand_coords = toCoordTriples(
    req.centered_ligand_coords ?? req.centeredLigandCoords ?? null
  );
  const rawLigId = req.ligand_id ?? req.ligandId ?? null;
  const ligand_id = rawLigId && String(rawLigId).trim() ? String(rawLigId).trim() : null;
  const rawSmooth = Number(req.smooth_passes ?? req.smoothPasses ?? 6);
  const smooth_passes = Number.isFinite(rawSmooth) ? Math.min(10, Math.max(0, Math.round(rawSmooth))) : 6;
  const rawSliceMode = req.slice_mode ?? req.sliceMode ?? null;
  const slice_mode = rawSliceMode && String(rawSliceMode).trim() ? String(rawSliceMode).trim().toLowerCase() : null;
  const slice_normal = (() => {
    const v = req.slice_normal ?? req.sliceNormal;
    if ((Array.isArray(v) || ArrayBuffer.isView(v)) && v.length >= 3) {
      const x = Number(v[0]);
      const y = Number(v[1]);
      const z = Number(v[2]);
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) return [x, y, z];
    }
    return null;
  })();
  const slice_center = (() => {
    const v = req.slice_center ?? req.sliceCenter;
    if ((Array.isArray(v) || ArrayBuffer.isView(v)) && v.length >= 3) {
      const x = Number(v[0]);
      const y = Number(v[1]);
      const z = Number(v[2]);
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) return [x, y, z];
    }
    return null;
  })();
  const rawSliceOff = Number(req.slice_offset ?? req.sliceOffset ?? 0);
  const slice_offset = Number.isFinite(rawSliceOff) ? Math.min(120, Math.max(-120, rawSliceOff)) : 0;
  const rawSliceThick = Number(req.slice_thickness ?? req.sliceThickness ?? 14);
  const slice_thickness = Number.isFinite(rawSliceThick) ? Math.min(160, Math.max(1, rawSliceThick)) : 14;
  const slice_invert = Boolean(req.slice_invert ?? req.sliceInvert ?? false);
  const rawExclude = req.exclude_residues ?? req.excludeResidues;
  const exclude_residues = Array.isArray(rawExclude)
    ? [...new Set(rawExclude.map((r) => String(r ?? '').trim()).filter(Boolean))].sort()
    : [];
  return {
    complex_id: complexId,
    scope,
    mode,
    probe_radius,
    resolution,
    chains: rawChains && rawChains.length > 0 ? rawChains : null,
    carve_mode,
    centered_ligand_coords,
    ligand_id,
    smooth_passes,
    ...(slice_mode ? { slice_mode } : {}),
    ...(slice_normal ? { slice_normal } : {}),
    ...(slice_center ? { slice_center } : {}),
    slice_offset,
    slice_thickness,
    slice_invert,
    ...(exclude_residues.length > 0 ? { exclude_residues } : {}),
  };
}

function toUint8Array(raw) {
  if (raw instanceof Uint8Array) return raw;
  if (raw instanceof ArrayBuffer) return new Uint8Array(raw);
  if (ArrayBuffer.isView(raw)) {
    return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  }
  if (Array.isArray(raw)) return new Uint8Array(raw);
  return new Uint8Array(0);
}

function sanitizeIdentifier(raw, fallback, maxLen = 48) {
  const cleaned = String(raw ?? '')
    .trim()
    .replace(/[^A-Za-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  const base = cleaned || fallback;
  return base.slice(0, maxLen);
}

function detectReceptorFormat(filename, content, explicitFormat) {
  if (explicitFormat) {
    const fmt = String(explicitFormat).trim().toLowerCase();
    if (fmt === ReceptorFormat.Pdb || fmt === ReceptorFormat.Mmcif) return fmt;
    throw new KiteStudioError({
      code: KiteErrorCode.UnsupportedFormat,
      message: `Unsupported receptor format "${explicitFormat}"`,
      field: 'format',
    });
  }
  const lower = String(filename || '').toLowerCase();
  if (lower.endsWith('.cif') || lower.endsWith('.mmcif')) return ReceptorFormat.Mmcif;
  if (lower.endsWith('.pdb') || lower.endsWith('.ent')) return ReceptorFormat.Pdb;
  const text = String(content || '');
  if (/_atom_site\./i.test(text) || /^data_/m.test(text)) return ReceptorFormat.Mmcif;
  if (/^(ATOM|HETATM)\s/m.test(text)) return ReceptorFormat.Pdb;
  throw new KiteStudioError({
    code: KiteErrorCode.UnsupportedFormat,
    message: `Unsupported receptor file format for "${filename || 'upload'}"`,
    field: 'filename',
  });
}

function detectLigandFormat(filename, content, explicitFormat) {
  if (explicitFormat) {
    const fmt = String(explicitFormat).trim().toLowerCase();
    if (fmt === LigandFormat.Sdf || fmt === LigandFormat.Mol2) return fmt;
    throw new KiteStudioError({
      code: KiteErrorCode.UnsupportedFormat,
      message: `Unsupported ligand format "${explicitFormat}"`,
      field: 'format',
    });
  }
  const lower = String(filename || '').toLowerCase();
  if (lower.endsWith('.sdf') || lower.endsWith('.sd')) return LigandFormat.Sdf;
  if (lower.endsWith('.mol2')) return LigandFormat.Mol2;
  const text = String(content || '');
  if (text.includes('@<TRIPOS>MOLECULE')) return LigandFormat.Mol2;
  if (text.includes('$$$$') || text.includes('M  END') || text.includes('V2000') || text.includes('V3000')) {
    return LigandFormat.Sdf;
  }
  throw new KiteStudioError({
    code: KiteErrorCode.UnsupportedFormat,
    message: `Unsupported ligand file format for "${filename || 'upload'}"`,
    field: 'filename',
  });
}

function normalizeCoordsArg(centeredCoords) {
  if (!centeredCoords) return null;
  if (Array.isArray(centeredCoords)) return centeredCoords;
  if (ArrayBuffer.isView(centeredCoords)) return Array.from(centeredCoords);
  return null;
}

function decodeTopologyPayload(id, buf, roundTripMs) {
  const decoded = decodeKiteFrame(buf, { verifyChecksum: true });
  if (decoded.header.kind !== FrameKind.TopologyBytes) {
    throw new Error(`Expected TopologyBytes (1), got kind ${decoded.header.kind}`);
  }
  const text = textDecoder.decode(decoded.payloadBytes);
  const trimmed = text.trimStart();
  if (trimmed.startsWith('{')) {
    const parsedComplex = JSON.parse(text);
    return {
      id: parsedComplex?.summary?.id || id,
      format: 'parsed-complex',
      parsedComplex,
      pdbText: null,
      transferBytes: buf.byteLength,
      payloadBytes: decoded.header.payloadLen,
      elementCount: decoded.header.elementCount,
      roundTripMs,
      checksumOk: decoded.header.checksumOk,
      requestId: decoded.header.requestId,
    };
  }
  return {
    id,
    format: 'pdb',
    parsedComplex: null,
    pdbText: text,
    transferBytes: buf.byteLength,
    payloadBytes: decoded.header.payloadLen,
    elementCount: decoded.header.elementCount,
    roundTripMs,
    checksumOk: decoded.header.checksumOk,
    requestId: decoded.header.requestId,
  };
}

function parseMmcifAtoms(cifText) {
  const lines = String(cifText || '').split(/\r?\n/);
  const atomSiteRows = [];
  let i = 0;

  while (i < lines.length) {
    const trimmed = lines[i].trim();
    if (trimmed === 'loop_') {
      i++;
      const cols = [];
      while (i < lines.length && lines[i].trim().startsWith('_')) {
        cols.push(lines[i].trim());
        i++;
      }
      const isAtomSite = cols.some((c) => c.startsWith('_atom_site.'));
      if (!isAtomSite) continue;

      const colIdx = new Map(cols.map((c, idx) => [c, idx]));
      while (i < lines.length) {
        const rawLine = lines[i].trim();
        if (
          !rawLine ||
          rawLine.startsWith('#') ||
          rawLine === 'loop_' ||
          rawLine.startsWith('_') ||
          rawLine.startsWith('data_')
        ) {
          break;
        }
        const tokens = [];
        let p = 0;
        while (p < rawLine.length) {
          while (p < rawLine.length && /\s/.test(rawLine[p])) p++;
          if (p >= rawLine.length) break;
          const q = rawLine[p];
          if (q === "'" || q === '"') {
            p++;
            const start = p;
            while (p < rawLine.length && rawLine[p] !== q) p++;
            tokens.push(rawLine.slice(start, p));
            if (p < rawLine.length) p++;
          } else {
            const start = p;
            while (p < rawLine.length && !/\s/.test(rawLine[p])) p++;
            tokens.push(rawLine.slice(start, p));
          }
        }
        if (tokens.length >= cols.length) {
          const get = (k, fb = '') => {
            const idx = colIdx.get(k);
            if (idx === undefined) return fb;
            const v = tokens[idx];
            return v === '.' || v === '?' ? fb : v;
          };
          const rec = (get('_atom_site.group_PDB', 'ATOM') || 'ATOM').toUpperCase();
          const alt = get('_atom_site.label_alt_id', '.');
          if (alt === '' || alt === '.' || alt === 'A') {
            const name = get('_atom_site.auth_atom_id') || get('_atom_site.label_atom_id', 'C');
            const resName = (get('_atom_site.auth_comp_id') || get('_atom_site.label_comp_id', 'UNK')).toUpperCase();
            const chain = (get('_atom_site.auth_asym_id') || get('_atom_site.label_asym_id', 'A')).slice(0, 1) || 'A';
            const resSeq = parseInt(get('_atom_site.auth_seq_id') || get('_atom_site.label_seq_id', '1'), 10) || 1;
            const elem = (get('_atom_site.type_symbol') || name.replace(/[^A-Za-z]/g, '').slice(0, 1) || 'C').toUpperCase();
            const x = parseFloat(get('_atom_site.Cartn_x'));
            const y = parseFloat(get('_atom_site.Cartn_y'));
            const z = parseFloat(get('_atom_site.Cartn_z'));
            if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) && elem !== 'H' && elem !== 'D') {
              atomSiteRows.push({ rec: rec === 'HETATM' ? 'HETATM' : 'ATOM', name, resName, chain, resSeq, elem, x, y, z });
            }
          }
        }
        i++;
      }
      continue;
    }
    i++;
  }
  return atomSiteRows;
}

function buildPdbTextFromAtoms(title, rows) {
  const lines = [`TITLE     ${String(title || 'KITE RECEPTOR').slice(0, 70)}`];
  let serial = 1;
  for (const a of rows) {
    const rec = (a.rec || 'ATOM').padEnd(6, ' ').slice(0, 6);
    const ser = String(serial++).padStart(5, ' ').slice(-5);
    const nm = String(a.name || 'C').trim();
    const atomField = nm.length >= 4 ? nm.slice(0, 4) : ` ${nm.padEnd(3, ' ')}`;
    const resName = String(a.resName || 'UNK').trim().padStart(3, ' ').slice(0, 3);
    const chain = String(a.chain || 'A').trim()[0] || 'A';
    const resSeq = String(a.resSeq ?? 1).padStart(4, ' ').slice(-4);
    const x = a.x.toFixed(3).padStart(8, ' ');
    const y = a.y.toFixed(3).padStart(8, ' ');
    const z = a.z.toFixed(3).padStart(8, ' ');
    const elem = String(a.elem || 'C').trim().toUpperCase().padStart(2, ' ').slice(-2);
    lines.push(`${rec}${ser} ${atomField} ${resName} ${chain}${resSeq}    ${x}${y}${z}  1.00 20.00          ${elem}  `);
  }
  lines.push('END');
  return lines.join('\n');
}

function parsePdbForFallback(pdbText, ligandRes = '') {
  const proteinAtoms = [];
  const hetAtoms = [];
  const metalAtoms = [];
  const helices = [];
  const sheets = [];
  const metalSet = new Set();
  const waterKeys = new Set();
  const chainSet = new Set();
  const targetRes = String(ligandRes || '').trim().toUpperCase();

  for (const line of pdbText.split(/\r?\n/)) {
    const rec = line.slice(0, 6).trim();
    if (rec === 'HELIX') {
      const hChain = line.slice(19, 20).trim() || 'A';
      const hStart = parseInt(line.slice(21, 25).trim(), 10);
      const hEnd = parseInt(line.slice(33, 37).trim(), 10);
      if (Number.isInteger(hStart) && Number.isInteger(hEnd)) {
        helices.push({ chain: hChain, start: hStart, end: hEnd });
      }
      continue;
    }
    if (rec === 'SHEET') {
      const sChain = line.slice(21, 22).trim() || 'A';
      const sStart = parseInt(line.slice(22, 26).trim(), 10);
      const sEnd = parseInt(line.slice(33, 37).trim(), 10);
      if (Number.isInteger(sStart) && Number.isInteger(sEnd)) {
        sheets.push({ chain: sChain, start: sStart, end: sEnd });
      }
      continue;
    }
    if (rec !== 'ATOM' && rec !== 'HETATM') continue;
    const altLoc = line[16] || ' ';
    if (altLoc !== ' ' && altLoc !== 'A') continue;

    const name = line.slice(12, 16).trim();
    const resName = line.slice(17, 20).trim().toUpperCase();
    const chain = (line.slice(21, 22).trim() || 'A');
    const resSeq = parseInt(line.slice(22, 26).trim(), 10) || 0;
    const insCode = line[26] || ' ';
    let elem = line.slice(76, 78).trim().toUpperCase();
    if (!elem) elem = name.replace(/[^A-Za-z]/g, '').slice(0, 1).toUpperCase() || 'C';
    if (elem === 'H') continue;

    const x = parseFloat(line.slice(30, 38));
    const y = parseFloat(line.slice(38, 46));
    const z = parseFloat(line.slice(46, 54));
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;

    chainSet.add(chain);
    if (rec === 'HETATM') {
      if (resName === 'HOH' || resName === 'WAT' || resName === 'DOD') {
        waterKeys.add(`${chain}:${resSeq}`);
        continue;
      }
      if (METAL_COFACTORS.has(resName) || METAL_COFACTORS.has(elem)) {
        const tag = `${resName} (${chain}:${resSeq})`;
        metalSet.add(tag);
        metalAtoms.push({ name, resName, chain, resSeq, insCode, elem, x, y, z });
      }
      hetAtoms.push({ name, resName, chain, resSeq, insCode, elem, x, y, z });
    } else {
      proteinAtoms.push({ name, resName, chain, resSeq, insCode, elem, x, y, z });
    }
  }

  let resolvedLigandRes = targetRes;
  if (!resolvedLigandRes && hetAtoms.length > 0) {
    const counts = new Map();
    for (const a of hetAtoms) {
      if (!SOLVENT_RESIDUES.has(a.resName)) {
        counts.set(a.resName, (counts.get(a.resName) || 0) + 1);
      }
    }
    let bestCount = -1;
    for (const [rn, cnt] of counts.entries()) {
      if (cnt > bestCount || (cnt === bestCount && rn > resolvedLigandRes)) {
        bestCount = cnt;
        resolvedLigandRes = rn;
      }
    }
  }

  const ligandAtoms = resolvedLigandRes
    ? hetAtoms.filter((a) => a.resName === resolvedLigandRes)
    : [];

  let cx = 0, cy = 0, cz = 0;
  const centroidSource = ligandAtoms.length > 0 ? ligandAtoms : proteinAtoms;
  if (centroidSource.length > 0) {
    for (const a of centroidSource) {
      cx += a.x; cy += a.y; cz += a.z;
    }
    cx /= centroidSource.length;
    cy /= centroidSource.length;
    cz /= centroidSource.length;
  }

  return {
    proteinAtoms,
    ligandAtoms,
    ligandRes: resolvedLigandRes,
    metalAtoms,
    metalCofactors: Array.from(metalSet),
    waterCount: waterKeys.size,
    chainIds: Array.from(chainSet).sort(),
    centroid: [cx, cy, cz],
    helices,
    sheets,
  };
}

function finalizeParsedLigand({
  name,
  sourceFile,
  format,
  allAtoms,
  rawBonds,
  properties,
  rawRecordText,
  fallbackIdx,
}) {
  const heavyIdxByOrig = new Map();
  const heavyAtoms = [];
  const elemCounts = new Map();
  let mw = 0;
  let has3d = false;

  allAtoms.forEach((a, origIdx) => {
    const elem = String(a.elem || 'C').trim().toUpperCase() || 'C';
    mw += ATOMIC_WEIGHTS[elem] ?? 12.011;
    elemCounts.set(elem, (elemCounts.get(elem) || 0) + 1);
    if (Math.abs(a.x) > 1e-4 || Math.abs(a.y) > 1e-4 || Math.abs(a.z) > 1e-4) {
      has3d = true;
    }
    if (elem !== 'H' && elem !== 'D') {
      const hIdx = heavyAtoms.length;
      heavyIdxByOrig.set(origIdx, hIdx);
      heavyAtoms.push({
        name: a.name || `${elem}${hIdx + 1}`,
        resName: 'LIG',
        elem,
        x: a.x,
        y: a.y,
        z: a.z,
      });
    }
  });

  if (heavyAtoms.length === 0) {
    return null;
  }

  const heavyBonds = [];
  const heavyDeg = new Array(heavyAtoms.length).fill(0);
  const singleHeavyBonds = [];
  for (const [o1, o2, order] of rawBonds) {
    const h1 = heavyIdxByOrig.get(o1);
    const h2 = heavyIdxByOrig.get(o2);
    if (h1 === undefined || h2 === undefined || h1 === h2) continue;
    const pair = h1 < h2 ? [h1, h2] : [h2, h1];
    heavyBonds.push(pair);
    heavyDeg[h1]++;
    heavyDeg[h2]++;
    if (order === 1) singleHeavyBonds.push(pair);
  }

  let rotBonds = 0;
  for (const [h1, h2] of singleHeavyBonds) {
    if (heavyDeg[h1] > 1 && heavyDeg[h2] > 1) rotBonds++;
  }
  const cyclomatic = Math.max(0, heavyBonds.length - heavyAtoms.length + 1);
  rotBonds = Math.max(0, rotBonds - cyclomatic);

  const orderedElems = [];
  if (elemCounts.has('C')) orderedElems.push('C');
  if (elemCounts.has('H')) orderedElems.push('H');
  for (const e of Array.from(elemCounts.keys()).sort()) {
    if (e !== 'C' && e !== 'H') orderedElems.push(e);
  }
  const formula = orderedElems
    .map((e) => {
      const cnt = elemCounts.get(e);
      return cnt > 1 ? `${e}${cnt}` : e;
    })
    .join('');

  const cleanName = String(name || '').trim() || `${sourceFile.replace(/\.[^.]+$/, '')}_${fallbackIdx + 1}`;
  return {
    name: cleanName,
    source_file: sourceFile,
    format,
    heavy_atom_count: heavyAtoms.length,
    total_atom_count: allAtoms.length,
    rotatable_bonds: rotBonds,
    molecular_weight: Number(mw.toFixed(2)),
    formula,
    has_3d_coords: has3d,
    fnv1a_hex: fnv1aHex(rawRecordText),
    properties,
    heavyAtoms,
    atoms: heavyAtoms.map((a) => ({
      name: a.name,
      res_name: a.resName,
      elem: a.elem,
    })),
    bonds: heavyBonds,
  };
}

function parseSdfRecords(content, sourceFile) {
  const records = String(content || '').split(/\$\$\$\$/);
  const parsed = [];
  const skipped = [];

  for (let rIdx = 0; rIdx < records.length; rIdx++) {
    const raw = records[rIdx];
    if (!raw || !raw.trim()) continue;
    const lines = raw.replace(/^\r?\n+/, '').split(/\r?\n/);
    if (lines.length < 4) {
      skipped.push(`Record #${rIdx + 1}: truncated molfile`);
      continue;
    }
    const molName = lines[0].trim();
    const countsLine = lines[3] || '';
    const isV3000 = countsLine.includes('V3000');
    const allAtoms = [];
    const rawBonds = [];

    if (isV3000) {
      const joined = [];
      for (let li = 4; li < lines.length; li++) {
        let cur = lines[li];
        while (cur.startsWith('M  V30 ') && cur.endsWith('-') && li + 1 < lines.length) {
          li++;
          const cont = lines[li].startsWith('M  V30 ') ? lines[li].slice(7) : lines[li];
          cur = cur.slice(0, -1) + cont;
        }
        joined.push(cur);
      }
      const idToIdx = new Map();
      let mode = '';
      for (const l of joined) {
        if (!l.startsWith('M  V30 ')) continue;
        const body = l.slice(7).trim();
        if (body === 'BEGIN ATOM') { mode = 'atom'; continue; }
        if (body === 'END ATOM') { mode = ''; continue; }
        if (body === 'BEGIN BOND') { mode = 'bond'; continue; }
        if (body === 'END BOND') { mode = ''; continue; }
        const parts = body.split(/\s+/);
        if (mode === 'atom' && parts.length >= 6) {
          const aid = parseInt(parts[0], 10);
          const elem = parts[1].toUpperCase();
          const x = parseFloat(parts[2]);
          const y = parseFloat(parts[3]);
          const z = parseFloat(parts[4]);
          if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
            idToIdx.set(aid, allAtoms.length);
            allAtoms.push({ elem, x, y, z, name: `${elem}${allAtoms.length + 1}` });
          }
        } else if (mode === 'bond' && parts.length >= 4) {
          const order = parseInt(parts[1], 10) || 1;
          const a1 = idToIdx.get(parseInt(parts[2], 10));
          const a2 = idToIdx.get(parseInt(parts[3], 10));
          if (a1 !== undefined && a2 !== undefined) {
            rawBonds.push([a1, a2, order]);
          }
        }
      }
    } else {
      const atomCount = parseInt(countsLine.slice(0, 3).trim(), 10);
      const bondCount = parseInt(countsLine.slice(3, 6).trim(), 10);
      if (!Number.isInteger(atomCount) || atomCount <= 0 || lines.length < 4 + atomCount) {
        skipped.push(`Record #${rIdx + 1}: invalid V2000 atom count`);
        continue;
      }
      for (let ai = 0; ai < atomCount; ai++) {
        const l = lines[4 + ai] || '';
        const x = parseFloat(l.slice(0, 10));
        const y = parseFloat(l.slice(10, 20));
        const z = parseFloat(l.slice(20, 30));
        const elem = l.slice(31, 34).trim().toUpperCase() || 'C';
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
          allAtoms.push({ elem, x, y, z, name: `${elem}${ai + 1}` });
        }
      }
      const bCount = Number.isInteger(bondCount) && bondCount > 0 ? bondCount : 0;
      for (let bi = 0; bi < bCount; bi++) {
        const l = lines[4 + atomCount + bi] || '';
        const a1 = parseInt(l.slice(0, 3).trim(), 10) - 1;
        const a2 = parseInt(l.slice(3, 6).trim(), 10) - 1;
        const order = parseInt(l.slice(6, 9).trim(), 10) || 1;
        if (a1 >= 0 && a2 >= 0 && a1 < allAtoms.length && a2 < allAtoms.length) {
          rawBonds.push([a1, a2, order]);
        }
      }
    }

    const properties = {};
    for (let li = 0; li < lines.length; li++) {
      const propMatch = /^>\s*<([^>]+)>/.exec(lines[li]);
      if (propMatch) {
        const key = propMatch[1].trim();
        const vals = [];
        li++;
        while (li < lines.length && lines[li].trim() !== '') {
          vals.push(lines[li].trim());
          li++;
        }
        properties[key] = vals.join('\n');
      }
    }

    const lig = finalizeParsedLigand({
      name: molName,
      sourceFile,
      format: LigandFormat.Sdf,
      allAtoms,
      rawBonds,
      properties,
      rawRecordText: raw,
      fallbackIdx: rIdx,
    });
    if (!lig) {
      skipped.push(`Record #${rIdx + 1}: no heavy atoms`);
      continue;
    }
    parsed.push(lig);
  }
  return { parsed, skipped };
}

function parseMol2Records(content, sourceFile) {
  const chunks = String(content || '').split('@<TRIPOS>MOLECULE').slice(1);
  const parsed = [];
  const skipped = [];

  for (let idx = 0; idx < chunks.length; idx++) {
    const raw = `@<TRIPOS>MOLECULE${chunks[idx]}`;
    const lines = raw.split(/\r?\n/);
    let section = '';
    let molName = '';
    let molLines = 0;
    const allAtoms = [];
    const atomIdMap = new Map();
    const rawBonds = [];

    for (const line of lines) {
      const t = line.trim();
      if (t.startsWith('@<TRIPOS>')) {
        section = t.slice(9).trim().toUpperCase();
        molLines = 0;
        continue;
      }
      if (!t || t.startsWith('#')) continue;
      if (section === 'MOLECULE') {
        if (molLines === 0) molName = t;
        molLines++;
      } else if (section === 'ATOM') {
        const parts = t.split(/\s+/);
        if (parts.length >= 6) {
          const aid = parseInt(parts[0], 10);
          const atomName = parts[1];
          const x = parseFloat(parts[2]);
          const y = parseFloat(parts[3]);
          const z = parseFloat(parts[4]);
          const typeBase = parts[5].split('.')[0].toUpperCase();
          const elem = typeBase.replace(/[^A-Z]/g, '').slice(0, 2) || 'C';
          if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
            atomIdMap.set(aid, allAtoms.length);
            allAtoms.push({ elem, x, y, z, name: atomName });
          }
        }
      } else if (section === 'BOND') {
        const parts = t.split(/\s+/);
        if (parts.length >= 4) {
          const a1 = atomIdMap.get(parseInt(parts[1], 10));
          const a2 = atomIdMap.get(parseInt(parts[2], 10));
          const order = parts[3] === '1' ? 1 : 2;
          if (a1 !== undefined && a2 !== undefined) {
            rawBonds.push([a1, a2, order]);
          }
        }
      }
    }

    const lig = finalizeParsedLigand({
      name: molName,
      sourceFile,
      format: LigandFormat.Mol2,
      allAtoms,
      rawBonds,
      properties: {},
      rawRecordText: raw,
      fallbackIdx: idx,
    });
    if (!lig) {
      skipped.push(`MOL2 #${idx + 1}: no heavy atoms`);
      continue;
    }
    parsed.push(lig);
  }
  return { parsed, skipped };
}

function buildCsvBytes(report) {
  const esc = (v) => {
    const s = String(v ?? '');
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const header = [
    'Rank',
    'Ligand ID',
    'Ligand Name',
    'Source File',
    'Format',
    'Status',
    'Heavy Atoms',
    'Rot. Bonds',
    'MW',
    'Best Affinity (kcal/mol)',
    'Best CNN Score',
    'Best CNN pK',
    'Best Native Score',
    'LE',
    'H-Bonds',
    'Best Engine',
    'Poses',
    'Elapsed (ms)',
  ];
  const lines = [header.map(esc).join(',')];
  for (const r of report.results || []) {
    lines.push(
      [
        r.rank,
        r.ligand_id,
        r.ligand_name,
        r.source_file,
        r.format,
        r.status,
        r.heavy_atom_count,
        r.rotatable_bonds,
        r.molecular_weight != null ? Number(r.molecular_weight).toFixed(2) : '',
        r.best_affinity_kcal != null ? Number(r.best_affinity_kcal).toFixed(2) : '',
        r.best_cnn_score != null ? Number(r.best_cnn_score).toFixed(4) : '',
        r.best_cnn_affinity_pk != null ? Number(r.best_cnn_affinity_pk).toFixed(3) : '',
        r.best_native_score != null ? Number(r.best_native_score).toFixed(3) : '',
        r.best_ligand_efficiency != null ? Number(r.best_ligand_efficiency).toFixed(3) : '',
        r.best_hbond_count ?? 0,
        r.best_source_engine || '',
        r.pose_count ?? 0,
        r.elapsed_ms ?? 0,
      ]
        .map(esc)
        .join(',')
    );
  }
  return new TextEncoder().encode(lines.join('\r\n'));
}

const AFFINITY_CSV_HEADERS = [
  'rank',
  'ligand_id',
  'ligand_name',
  'source_file',
  'format',
  'status',
  'best_cnn_score',
  'best_cnn_affinity_pk',
  'best_native_score',
  'best_affinity_kcal',
  'ligand_efficiency',
  'hbond_count',
  'heavy_atoms',
  'rotatable_bonds',
  'molecular_weight',
  'best_source_engine',
  'pose_count',
  'vdw_kcal',
  'hbond_kcal',
  'hydrophobic_kcal',
  'electrostatic_kcal',
  'metal_kcal',
  'torsion_penalty',
  'elapsed_ms',
  'error',
  'boltz2_rescored',
  'boltz2_affinity_rank',
  'boltz2_hybrid_s_rank',
  'boltz2_hybrid_pk',
  'boltz2_best_s_rank',
  'boltz2_best_p_bind',
  'boltz2_best_y_hat_log10_um',
  'boltz2_msa_source',
];

function formatFiniteNum(val, decimals, asNumber = false) {
  if (val === null || val === undefined || val === '') return '';
  const n = Number(val);
  if (!Number.isFinite(n)) return '';
  const norm = Math.abs(n) < 1e-6 ? 0 : n;
  return asNumber ? Number(norm.toFixed(decimals)) : norm.toFixed(decimals);
}

function buildAffinityTableRows(report, { numeric = false } = {}) {
  const fmtNum = (v, d) => formatFiniteNum(v, d, numeric);
  const rows = [...(report?.results || [])];
  if (report?.boltz2_affinity_enabled) {
    rows.sort(
      (a, b) =>
        (a?.boltz2_affinity_rank ?? Number.MAX_SAFE_INTEGER) -
          (b?.boltz2_affinity_rank ?? Number.MAX_SAFE_INTEGER) ||
        (a?.rank ?? 0) - (b?.rank ?? 0)
    );
  }
  return rows.map((r) => {
    const bd = r?.poses?.[0]?.breakdown || null;
    const poses = Array.isArray(r?.poses) ? r.poses : [];
    const rescored =
      r?.boltz2_affinity_rank != null ||
      r?.boltz2_best_s_rank != null ||
      poses.some((p) => p?.boltz2_affinity != null);
    let bestYHat = null;
    let bestAffRank = Number.MAX_SAFE_INTEGER;
    for (const p of poses) {
      const a = p?.boltz2_affinity;
      if (a && (a.affinity_rank ?? Number.MAX_SAFE_INTEGER) < bestAffRank) {
        bestAffRank = a.affinity_rank ?? Number.MAX_SAFE_INTEGER;
        bestYHat = a.y_hat_log10_um ?? null;
      }
    }
    if (bestYHat == null && r?.boltz2_hybrid_pk != null && Number.isFinite(Number(r.boltz2_hybrid_pk))) {
      bestYHat = 6.0 - Number(r.boltz2_hybrid_pk);
    }
    return [
      r?.rank ?? 0,
      r?.ligand_id ?? '',
      r?.ligand_name ?? '',
      r?.source_file ?? '',
      r?.format ?? '',
      r?.status ?? '',
      fmtNum(r?.best_cnn_score, 4),
      fmtNum(r?.best_cnn_affinity_pk, 3),
      fmtNum(r?.best_native_score, 3),
      fmtNum(r?.best_affinity_kcal, 3),
      fmtNum(r?.best_ligand_efficiency, 3),
      r?.best_hbond_count ?? 0,
      r?.heavy_atom_count ?? 0,
      r?.rotatable_bonds ?? 0,
      fmtNum(r?.molecular_weight, 2),
      r?.best_source_engine || '',
      r?.pose_count ?? 0,
      fmtNum(bd?.vdw_kcal, 3),
      fmtNum(bd?.hbond_kcal, 3),
      fmtNum(bd?.hydrophobic_kcal, 3),
      fmtNum(bd?.electrostatic_kcal, 3),
      fmtNum(bd?.metal_kcal, 3),
      fmtNum(bd?.torsion_penalty, 3),
      r?.elapsed_ms ?? 0,
      r?.error || '',
      rescored ? 'true' : 'false',
      r?.boltz2_affinity_rank != null ? r.boltz2_affinity_rank : '',
      fmtNum(r?.boltz2_hybrid_s_rank, 4),
      fmtNum(r?.boltz2_hybrid_pk, 3),
      fmtNum(r?.boltz2_best_s_rank, 4),
      fmtNum(r?.boltz2_best_p_bind, 4),
      fmtNum(bestYHat, 4),
      r?.boltz2_msa_source || '',
    ];
  });
}

function buildAffinityCsvBytes(report) {
  const esc = (v) => {
    const s = String(v ?? '');
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const bodyRows = buildAffinityTableRows(report, { numeric: false });
  const lines = [AFFINITY_CSV_HEADERS.map(esc).join(',')];
  for (const cells of bodyRows) {
    lines.push(cells.map(esc).join(','));
  }
  lines.push('');
  return new TextEncoder().encode(lines.join('\r\n'));
}

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

function crc32Bytes(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildStoredZip(entries) {
  const enc = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const { name, data } of entries) {
    const nameBytes = enc.encode(name);
    const body = typeof data === 'string' ? enc.encode(data) : data;
    const crc = crc32Bytes(body);

    const local = new Uint8Array(30 + nameBytes.length + body.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0, true);
    lv.setUint16(8, 0, true);
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, body.length, true);
    lv.setUint32(22, body.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    local.set(nameBytes, 30);
    local.set(body, 30 + nameBytes.length);
    localParts.push(local);

    const central = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(central.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, body.length, true);
    cv.setUint32(24, body.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    central.set(nameBytes, 46);
    centralParts.push(central);

    offset += local.length;
  }

  const centralSize = centralParts.reduce((s, p) => s + p.length, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  const out = new Uint8Array(offset + centralSize + eocd.length);
  let pos = 0;
  for (const p of localParts) { out.set(p, pos); pos += p.length; }
  for (const p of centralParts) { out.set(p, pos); pos += p.length; }
  out.set(eocd, pos);
  return out;
}

function buildXlsxBytes(report) {
  const xmlEsc = (s) =>
    String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  const colName = (idx) => {
    let n = idx + 1;
    let out = '';
    while (n > 0) {
      const rem = (n - 1) % 26;
      out = String.fromCharCode(65 + rem) + out;
      n = Math.floor((n - 1) / 26);
    }
    return out;
  };
  const rows = [
    [
      'Rank', 'Ligand ID', 'Ligand Name', 'Source File', 'Format', 'Status',
      'Heavy Atoms', 'Rot. Bonds', 'MW', 'Best Affinity (kcal/mol)',
      'Best CNN Score', 'Best CNN pK', 'Best Native Score', 'LE',
      'H-Bonds', 'Best Engine', 'Poses', 'Elapsed (ms)',
    ],
  ];
  for (const r of report.results || []) {
    rows.push([
      r.rank,
      r.ligand_id,
      r.ligand_name,
      r.source_file,
      r.format,
      r.status,
      r.heavy_atom_count,
      r.rotatable_bonds,
      r.molecular_weight != null ? Number(r.molecular_weight) : '',
      r.best_affinity_kcal != null ? Number(r.best_affinity_kcal) : '',
      r.best_cnn_score != null ? Number(r.best_cnn_score) : '',
      r.best_cnn_affinity_pk != null ? Number(r.best_cnn_affinity_pk) : '',
      r.best_native_score != null ? Number(r.best_native_score) : '',
      r.best_ligand_efficiency != null ? Number(r.best_ligand_efficiency) : '',
      r.best_hbond_count ?? 0,
      r.best_source_engine || '',
      r.pose_count ?? 0,
      r.elapsed_ms ?? 0,
    ]);
  }
  const encodeSheetXml = (sheetRows) => {
    const body = sheetRows
      .map((cells, rIdx) => {
        const rowNum = rIdx + 1;
        const cellsXml = cells
          .map((val, cIdx) => {
            if (val === '' || val === null || val === undefined) return '';
            const ref = `${colName(cIdx)}${rowNum}`;
            if (typeof val === 'number' && Number.isFinite(val)) {
              return `<c r="${ref}"><v>${val}</v></c>`;
            }
            return `<c r="${ref}" t="inlineStr"><is><t>${xmlEsc(val)}</t></is></c>`;
          })
          .join('');
        return `<row r="${rowNum}">${cellsXml}</row>`;
      })
      .join('');
    return (
      `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>` +
      `<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">` +
      `<sheetData>${body}</sheetData>` +
      `</worksheet>`
    );
  };

  const sheetXml = encodeSheetXml(rows);
  const hasAffinitySheet = Boolean(report?.boltz2_affinity_enabled);

  const rootRelsXml =
    `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>` +
    `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">` +
    `<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>` +
    `</Relationships>`;

  if (hasAffinitySheet) {
    const metaRows = [
      ['Parameter', 'Value'],
      ['batch_id', report?.batch_id || ''],
      ['complex_id', report?.complex_id || ''],
      ['boltz2_affinity_enabled', 'true'],
      ['boltz2_rescored_count', Number(report?.boltz2_rescored_count ?? 0)],
      ['boltz2_msa_mode', report?.boltz2_msa_source || report?.affinity?.msa_mode || 'none'],
      ['boltz2_gpu_device', report?.boltz2_gpu_device || 'cuda'],
    ];
    const affinityRows = [AFFINITY_CSV_HEADERS, ...buildAffinityTableRows(report, { numeric: true })];

    const workbookXml =
      `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>` +
      `<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" ` +
      `xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">` +
      `<sheets>` +
      `<sheet name="Screening" sheetId="1" r:id="rId1"/>` +
      `<sheet name="Run Metadata" sheetId="2" r:id="rId2"/>` +
      `<sheet name="Boltz-2 GPU Affinity" sheetId="3" r:id="rId3"/>` +
      `</sheets></workbook>`;

    const contentTypesXml =
      `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>` +
      `<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">` +
      `<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>` +
      `<Default Extension="xml" ContentType="application/xml"/>` +
      `<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>` +
      `<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>` +
      `<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>` +
      `<Override PartName="/xl/worksheets/sheet3.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>` +
      `</Types>`;

    const wbRelsXml =
      `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>` +
      `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">` +
      `<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>` +
      `<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>` +
      `<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>` +
      `</Relationships>`;

    return buildStoredZip([
      { name: '[Content_Types].xml', data: contentTypesXml },
      { name: '_rels/.rels', data: rootRelsXml },
      { name: 'xl/workbook.xml', data: workbookXml },
      { name: 'xl/_rels/workbook.xml.rels', data: wbRelsXml },
      { name: 'xl/worksheets/sheet1.xml', data: sheetXml },
      { name: 'xl/worksheets/sheet2.xml', data: encodeSheetXml(metaRows) },
      { name: 'xl/worksheets/sheet3.xml', data: encodeSheetXml(affinityRows) },
    ]);
  }

  const workbookXml =
    `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>` +
    `<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" ` +
    `xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">` +
    `<sheets><sheet name="Screening" sheetId="1" r:id="rId1"/></sheets></workbook>`;

  const contentTypesXml =
    `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>` +
    `<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">` +
    `<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>` +
    `<Default Extension="xml" ContentType="application/xml"/>` +
    `<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>` +
    `<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>` +
    `</Types>`;

  const wbRelsXml =
    `<?xml version="1.0" encoding="UTF-8" standalone="yes"?>` +
    `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">` +
    `<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>` +
    `</Relationships>`;

  return buildStoredZip([
    { name: '[Content_Types].xml', data: contentTypesXml },
    { name: '_rels/.rels', data: rootRelsXml },
    { name: 'xl/workbook.xml', data: workbookXml },
    { name: 'xl/_rels/workbook.xml.rels', data: wbRelsXml },
    { name: 'xl/worksheets/sheet1.xml', data: sheetXml },
  ]);
}

function computeFallbackInteractions(
  parsed,
  centeredCoords = null,
  overrideLigandAtoms = null,
  overrideCentroid = null
) {
  const { proteinAtoms, metalAtoms } = parsed;
  const ligSource = overrideLigandAtoms || parsed.ligandAtoms;
  const centroid = overrideCentroid || parsed.centroid;
  const ligCoords = ligSource.map((a, idx) => {
    if (centeredCoords && centeredCoords.length >= (idx + 1) * 3) {
      return {
        ...a,
        x: centeredCoords[idx * 3] + centroid[0],
        y: centeredCoords[idx * 3 + 1] + centroid[1],
        z: centeredCoords[idx * 3 + 2] + centroid[2],
      };
    }
    return a;
  });

  const rows = [];
  const acidRes = new Set(['ASP', 'GLU']);
  const baseRes = new Set(['LYS', 'ARG', 'HIS']);

  for (const p of proteinAtoms) {
    for (const l of ligCoords) {
      const dx = p.x - l.x;
      const dy = p.y - l.y;
      const dz = p.z - l.z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > 4.2 * 4.2) continue;
      const d = Math.sqrt(d2);

      const pPolar = p.elem === 'N' || p.elem === 'O';
      const lPolar = l.elem === 'N' || l.elem === 'O';

      if (
        d <= 4.0 &&
        ((acidRes.has(p.resName) && (p.name.startsWith('OD') || p.name.startsWith('OE')) && l.elem === 'N') ||
          (baseRes.has(p.resName) && (p.name.startsWith('NZ') || p.name.startsWith('NH')) && l.elem === 'O'))
      ) {
        rows.push({
          kind: 'SaltBridge',
          chain: p.chain,
          res_seq: p.resSeq,
          res_name: p.resName,
          protein_atom: p.name,
          ligand_atom: l.name,
          distance_angstrom: Number(d.toFixed(3)),
        });
      } else if (pPolar && lPolar && d >= 2.4 && d <= 3.5) {
        rows.push({
          kind: 'HydrogenBond',
          chain: p.chain,
          res_seq: p.resSeq,
          res_name: p.resName,
          protein_atom: p.name,
          ligand_atom: l.name,
          distance_angstrom: Number(d.toFixed(3)),
        });
      } else if (p.elem === 'C' && l.elem === 'C' && d >= 3.2 && d <= 4.2) {
        rows.push({
          kind: 'Hydrophobic',
          chain: p.chain,
          res_seq: p.resSeq,
          res_name: p.resName,
          protein_atom: p.name,
          ligand_atom: l.name,
          distance_angstrom: Number(d.toFixed(3)),
        });
      }
    }
  }

  for (const m of metalAtoms) {
    for (const l of ligCoords) {
      if (l.elem !== 'N' && l.elem !== 'O' && l.elem !== 'S') continue;
      const d = Math.hypot(m.x - l.x, m.y - l.y, m.z - l.z);
      if (d <= 2.8) {
        rows.push({
          kind: 'MetalCoordination',
          chain: m.chain,
          res_seq: m.resSeq,
          res_name: m.resName,
          protein_atom: m.name,
          ligand_atom: l.name,
          distance_angstrom: Number(d.toFixed(3)),
        });
      }
    }
  }

  const order = { MetalCoordination: 0, SaltBridge: 1, HydrogenBond: 2, Hydrophobic: 3 };
  rows.sort((a, b) => (order[a.kind] ?? 9) - (order[b.kind] ?? 9) || a.distance_angstrom - b.distance_angstrom);

  // Deduplicate hydrophobic per residue to prevent clutter
  const kept = [];
  const seenHydro = new Set();
  for (const r of rows) {
    if (r.kind === 'Hydrophobic') {
      const k = `${r.chain}:${r.res_seq}`;
      if (seenHydro.has(k)) continue;
      seenHydro.add(k);
    }
    kept.push(r);
    if (kept.length >= 40) break;
  }
  return kept;
}

const FB_COV_RAD = { H: 0.31, C: 0.76, N: 0.71, O: 0.66, S: 1.05, P: 1.07, F: 0.57, CL: 1.02, BR: 1.2, I: 1.39 };

function fbNormalizeDiagramKind(kind) {
  const k = String(kind || '').toLowerCase();
  if (k.includes('metal')) return 'metal_coordination';
  if (k.includes('salt')) return 'salt_bridge';
  if (k.includes('cation')) return 'cation_pi';
  if (k.includes('pipi') || k.includes('pi_pi')) return 'pi_pi';
  if (k.includes('hydrogen') || k === 'hbond') return 'hydrogen_bond';
  return 'hydrophobic';
}

function fbClassifyRes(resName, proteinAtom) {
  const rn = String(resName || '').toUpperCase();
  if (['ASP', 'GLU'].includes(rn)) return 'acidic';
  if (['LYS', 'ARG', 'HIS'].includes(rn)) return 'basic';
  if (['MG', 'ZN', 'FE', 'MN', 'CA', 'CU', 'CO', 'NI'].includes(rn) || String(proteinAtom || '').startsWith('ZN')) return 'metal';
  if (['SER', 'THR', 'ASN', 'GLN', 'TYR', 'CYS', 'TRP'].includes(rn)) return 'polar';
  return 'hydrophobic';
}

function fbProjectLigandPca(ligAtoms) {
  const n = ligAtoms.length;
  if (n === 0) return [];
  let cx = 0, cy = 0, cz = 0;
  for (const a of ligAtoms) { cx += a.x; cy += a.y; cz += a.z; }
  cx /= n; cy /= n; cz /= n;
  const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const a of ligAtoms) {
    const v = [a.x - cx, a.y - cy, a.z - cz];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) cov[r][c] += v[r] * v[c] / n;
  }
  const eigVec = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const aMat = cov.map((r) => [...r]);
  for (let sweep = 0; sweep < 18; sweep++) {
    for (let p = 0; p < 2; p++) {
      for (let q = p + 1; q < 3; q++) {
        const g = aMat[p][q];
        if (Math.abs(g) < 1e-10) continue;
        const tau = (aMat[q][q] - aMat[p][p]) / (2 * g);
        const t = Math.sign(tau || 1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        const app = aMat[p][p], aqq = aMat[q][q];
        aMat[p][p] = app - t * g;
        aMat[q][q] = aqq + t * g;
        aMat[p][q] = 0; aMat[q][p] = 0;
        for (let k = 0; k < 3; k++) {
          if (k !== p && k !== q) {
            const akp = aMat[k][p], akq = aMat[k][q];
            aMat[k][p] = aMat[p][k] = c * akp - s * akq;
            aMat[k][q] = aMat[q][k] = s * akp + c * akq;
          }
          const vp = eigVec[k][p], vq = eigVec[k][q];
          eigVec[k][p] = c * vp - s * vq;
          eigVec[k][q] = s * vp + c * vq;
        }
      }
    }
  }
  const axes = [0, 1, 2].sort((i, j) => aMat[j][j] - aMat[i][i]);
  const ax0 = [eigVec[0][axes[0]], eigVec[1][axes[0]], eigVec[2][axes[0]]];
  const ax1 = [eigVec[0][axes[1]], eigVec[1][axes[1]], eigVec[2][axes[1]]];
  const ax2 = [eigVec[0][axes[2]], eigVec[1][axes[2]], eigVec[2][axes[2]]];
  const pts = ligAtoms.map((a) => {
    const dx = a.x - cx, dy = a.y - cy, dz = a.z - cz;
    return [
      dx * ax0[0] + dy * ax0[1] + dz * ax0[2],
      dx * ax1[0] + dy * ax1[1] + dz * ax1[2],
      dx * ax2[0] + dy * ax2[1] + dz * ax2[2],
    ];
  });
  let maxZ = 1e-6;
  for (const p of pts) maxZ = Math.max(maxZ, Math.abs(p[2]));
  return pts.map((p) => [p[0], p[1], Math.max(-1, Math.min(1, p[2] / maxZ))]);
}

function buildFallbackInteractionDiagram2d(data, activeLigandAtoms, interactions, ligandMeta = {}) {
  const complexId = data.entry.id;
  const ligandRes = ligandMeta.ligandRes || data.parsed.ligandRes || 'LIG';
  const ligandName = ligandMeta.ligandName || data.entry.title || ligandRes;
  const proj = fbProjectLigandPca(activeLigandAtoms);
  const n = activeLigandAtoms.length;

  const adj = Array.from({ length: n }, () => []);
  const bonds = [];
  for (let i = 0; i < n; i++) {
    const ei = String(activeLigandAtoms[i].elem || 'C').toUpperCase();
    const ri = FB_COV_RAD[ei] || 0.76;
    for (let j = i + 1; j < n; j++) {
      const ej = String(activeLigandAtoms[j].elem || 'C').toUpperCase();
      const rj = FB_COV_RAD[ej] || 0.76;
      const d = Math.hypot(
        activeLigandAtoms[i].x - activeLigandAtoms[j].x,
        activeLigandAtoms[i].y - activeLigandAtoms[j].y,
        activeLigandAtoms[i].z - activeLigandAtoms[j].z
      );
      if (d <= ri + rj + 0.45) {
        adj[i].push(j);
        adj[j].push(i);
        bonds.push({
          a: i,
          b: j,
          order: d < 1.38 && (ei !== 'C' || ej !== 'C') ? 'double' : 'single',
          in_ring: false,
          is_wedge: false,
        });
      }
    }
  }

  const ringAtomsSet = new Set();
  const seenRingSig = new Set();
  const ligandRings = [];
  for (const b of bonds) {
    const queue = [[b.a, [b.a]]];
    const vis = new Set([b.a]);
    let found = null;
    while (queue.length > 0 && !found) {
      const [cur, path] = queue.shift();
      if (path.length > 6) continue;
      for (const nxt of adj[cur]) {
        if ((cur === b.a && nxt === b.b) || (cur === b.b && nxt === b.a)) continue;
        if (nxt === b.b && path.length >= 4 && path.length <= 5) {
          found = [...path, b.b];
          break;
        }
        if (!vis.has(nxt) && path.length < 5) {
          vis.add(nxt);
          queue.push([nxt, [...path, nxt]]);
        }
      }
    }
    if (found) {
      const sig = [...found].sort((x, y) => x - y).join('-');
      if (!seenRingSig.has(sig)) {
        seenRingSig.add(sig);
        let rcx = 0, rcy = 0;
        for (const idx of found) {
          ringAtomsSet.add(idx);
          rcx += proj[idx][0];
          rcy += proj[idx][1];
        }
        rcx /= found.length;
        rcy /= found.length;
        let rad = 0;
        for (const idx of found) rad += Math.hypot(proj[idx][0] - rcx, proj[idx][1] - rcy);
        const allHeavy = found.every((idx) => ['C', 'N'].includes(String(activeLigandAtoms[idx].elem || 'C').toUpperCase()));
        ligandRings.push({
          atom_indices: found,
          cx: Number(rcx.toFixed(3)),
          cy: Number(rcy.toFixed(3)),
          radius: Number((rad / found.length).toFixed(3)),
          is_aromatic: allHeavy && (found.length === 5 || found.length === 6),
        });
      }
    }
  }
  for (const b of bonds) {
    if (ringAtomsSet.has(b.a) && ringAtomsSet.has(b.b)) {
      b.in_ring = true;
      const ringArom = ligandRings.some((r) => r.is_aromatic && r.atom_indices.includes(b.a) && r.atom_indices.includes(b.b));
      if (ringArom) b.order = 'aromatic';
    }
  }

  let lMinX = n ? Infinity : -2, lMinY = n ? Infinity : -2;
  let lMaxX = n ? -Infinity : 2, lMaxY = n ? -Infinity : 2;
  const ligandAtoms = activeLigandAtoms.map((a, idx) => {
    const [x, y, z] = proj[idx] || [0, 0, 0];
    lMinX = Math.min(lMinX, x); lMinY = Math.min(lMinY, y);
    lMaxX = Math.max(lMaxX, x); lMaxY = Math.max(lMaxY, y);
    const elem = String(a.elem || 'C').toUpperCase();
    const deg = adj[idx]?.length || 0;
    let protClose = 0;
    for (let k = 0; k < data.parsed.proteinAtoms.length; k += 2) {
      const pa = data.parsed.proteinAtoms[k];
      if ((pa.x - a.x) ** 2 + (pa.y - a.y) ** 2 + (pa.z - a.z) ** 2 <= 25) protClose++;
    }
    return {
      index: idx,
      atom_name: a.name || `A${idx + 1}`,
      elem,
      label: elem === 'C' ? '' : (deg <= 1 && (elem === 'O' || elem === 'N') ? `${elem}H` : elem),
      x: Number(x.toFixed(3)),
      y: Number(y.toFixed(3)),
      z_depth: Number(z.toFixed(3)),
      formal_charge: 0,
      solvent_exposure: Number(Math.max(0.05, Math.min(0.95, 1 - protClose / 16)).toFixed(2)),
      in_ring: ringAtomsSet.has(idx),
      is_aromatic: ligandRings.some((r) => r.is_aromatic && r.atom_indices.includes(idx)),
      degree: deg,
    };
  });

  const ligNameMap = new Map(ligandAtoms.map((la) => [la.atom_name, la]));
  const resGroups = new Map();
  for (const row of interactions || []) {
    const rKey = `${row.chain}:${row.res_seq}`;
    if (!resGroups.has(rKey)) resGroups.set(rKey, []);
    resGroups.get(rKey).push(row);
  }

  const resEntries = Array.from(resGroups.entries()).slice(0, 10);
  const spreadR = Math.max(lMaxX - lMinX, lMaxY - lMinY, 4.0) * 0.58 + 3.2;
  const residues = [];
  const contacts = [];
  let totalDg = 0;

  const placedAngles = [];
  resEntries.forEach(([rKey, list], idx) => {
    const best = list[0];
    const targetLig = ligNameMap.get(best.ligand_atom) || ligandAtoms[0] || { x: 0, y: 0, index: 0 };
    let ang = Math.atan2(targetLig.y, targetLig.x);
    if (Math.hypot(targetLig.x, targetLig.y) < 0.45) ang = (idx * 2 * Math.PI) / Math.max(1, resEntries.length);
    for (let pass = 0; pass < 8; pass++) {
      let clash = false;
      for (const prev of placedAngles) {
        let diff = Math.abs(ang - prev) % (2 * Math.PI);
        if (diff > Math.PI) diff = 2 * Math.PI - diff;
        if (diff < 0.46) { ang += 0.48; clash = true; break; }
      }
      if (!clash) break;
    }
    placedAngles.push(ang);

    const cosA = Math.cos(ang), sinA = Math.sin(ang);
    const tipDist = Math.max(Math.hypot(targetLig.x, targetLig.y) + 2.3, spreadR - 1.5);
    const caDist = tipDist + 2.2;
    const tipX = Number((cosA * tipDist).toFixed(3));
    const tipY = Number((sinA * tipDist).toFixed(3));
    const caX = Number((cosA * caDist).toFixed(3));
    const caY = Number((sinA * caDist).toFixed(3));

    const resClass = fbClassifyRes(best.res_name, best.protein_atom);
    const tipElem = ['N', 'O', 'S', 'Z'].includes(String(best.protein_atom || '').slice(0, 1))
      ? String(best.protein_atom).slice(0, 1)
      : 'C';
    const isBackbone = ['N', 'O', 'CA', 'C'].includes(String(best.protein_atom || '').toUpperCase());

    let resDg = 0;
    let minD = Infinity;
    list.slice(0, 2).forEach((row, cIdx) => {
      const k = fbNormalizeDiagramKind(row.kind);
      const dg = k === 'salt_bridge' ? -2.8 : k === 'metal_coordination' ? -3.4 : k === 'hydrogen_bond' ? -2.1 : -0.9;
      resDg += dg;
      totalDg += dg;
      minD = Math.min(minD, row.distance_angstrom || 3.2);
      const la = ligNameMap.get(row.ligand_atom) || targetLig;
      contacts.push({
        id: `c_${rKey}_${cIdx}`,
        kind: k,
        residue_key: rKey,
        chain: row.chain,
        res_seq: row.res_seq,
        res_name: row.res_name,
        protein_atom: row.protein_atom,
        ligand_atom: row.ligand_atom,
        ligand_atom_index: la?.index ?? null,
        ligand_ring_index: null,
        target_x: la?.x ?? 0,
        target_y: la?.y ?? 0,
        donor_is_ligand: k === 'hydrogen_bond' ? (row.ligand_atom?.startsWith('N') && row.protein_atom?.startsWith('O')) : null,
        distance_angstrom: Number((row.distance_angstrom || 3.2).toFixed(2)),
        estimated_dg_kcal: dg,
        protein_coords_3d: null,
        ligand_coords_3d: null,
      });
    });

    residues.push({
      key: rKey,
      chain: best.chain,
      res_seq: best.res_seq,
      ins_code: '',
      res_name: best.res_name,
      code1: AA3_TO_1[best.res_name] || 'X',
      res_class: resClass,
      is_backbone_contact: isBackbone,
      ca_x: caX,
      ca_y: caY,
      tip_x: tipX,
      tip_y: tipY,
      tip_label: tipElem === 'C' ? '' : tipElem,
      tip_elem: tipElem,
      tip_charge: resClass === 'acidic' ? -1 : resClass === 'basic' ? 1 : 0,
      angle_rad: Number(ang.toFixed(3)),
      estimated_dg_kcal: Number(resDg.toFixed(1)),
      min_distance_angstrom: Number((Number.isFinite(minD) ? minD : 3.2).toFixed(2)),
    });
  });

  const byChain = new Map();
  for (const r of residues) {
    if (!byChain.has(r.chain)) byChain.set(r.chain, []);
    byChain.get(r.chain).push(r);
  }
  const chainNames = Array.from(byChain.keys()).sort();
  const ribbonSegments = [];
  const sequenceGaps = [];
  chainNames.forEach((chain, chainIndex) => {
    const list = byChain.get(chain).sort((a, b) => a.res_seq - b.res_seq);
    let segStart = 0;
    for (let i = 1; i <= list.length; i++) {
      if (i === list.length || list[i].res_seq - list[i - 1].res_seq > 12) {
        const slice = list.slice(segStart, i);
        ribbonSegments.push({
          chain,
          chain_index: chainIndex,
          residue_keys: slice.map((r) => r.key),
          start_res_seq: slice[0].res_seq,
          end_res_seq: slice[slice.length - 1].res_seq,
        });
        if (i < list.length) {
          const a = slice[slice.length - 1];
          const b = list[i];
          sequenceGaps.push({
            chain,
            from_res_seq: a.res_seq,
            to_res_seq: b.res_seq,
            skipped_count: Math.max(0, b.res_seq - a.res_seq - 1),
            x: Number(((a.ca_x + b.ca_x) * 0.5).toFixed(2)),
            y: Number(((a.ca_y + b.ca_y) * 0.5).toFixed(2)),
            label: `${a.res_seq} ⋯ ${b.res_seq}`,
          });
        }
        segStart = i;
      }
    }
  });

  let dMinX = lMinX - 2.5, dMinY = lMinY - 2.5, dMaxX = lMaxX + 2.5, dMaxY = lMaxY + 2.5;
  for (const r of residues) {
    dMinX = Math.min(dMinX, r.ca_x - 1.6, r.tip_x - 0.8);
    dMinY = Math.min(dMinY, r.ca_y - 1.6, r.tip_y - 0.8);
    dMaxX = Math.max(dMaxX, r.ca_x + 1.6, r.tip_x + 0.8);
    dMaxY = Math.max(dMaxY, r.ca_y + 1.6, r.tip_y + 0.8);
  }

  return {
    complex_id: complexId,
    ligand_res: ligandRes,
    ligand_name: ligandName,
    total_estimated_dg_kcal: Number(totalDg.toFixed(1)),
    ligand_bounds: [Number(lMinX.toFixed(2)), Number(lMinY.toFixed(2)), Number(lMaxX.toFixed(2)), Number(lMaxY.toFixed(2))],
    diagram_bounds: [Number(dMinX.toFixed(2)), Number(dMinY.toFixed(2)), Number(dMaxX.toFixed(2)), Number(dMaxY.toFixed(2))],
    ligand_atoms: ligandAtoms,
    ligand_bonds: bonds,
    ligand_rings: ligandRings,
    residues,
    contacts,
    ribbon_segments: ribbonSegments,
    sequence_gaps: sequenceGaps,
    residue_links: [],
    hidden_partner_count: 0,
    water_bridges: [],
  };
}

/**
 * Coalescing "latest wins" scheduler so slow async WebGPU scene updates never fall behind 30 Hz pose streams.
 */
function createLatestWinsDispatcher(onPose, onComplete, onError) {
  let latestPose = null;
  let draining = false;
  let stopped = false;
  let receivedCount = 0;
  let appliedCount = 0;
  let targetCount = Infinity;

  async function drain() {
    if (draining || stopped) return;
    draining = true;
    try {
      while (!stopped && latestPose !== null) {
        const next = latestPose;
        latestPose = null;
        await onPose(next);
        appliedCount++;
      }
      if (!stopped && receivedCount >= targetCount) {
        stopped = true;
        onComplete?.({
          receivedCount,
          appliedCount,
          coalescedDropped: Math.max(0, receivedCount - appliedCount),
        });
      }
    } catch (err) {
      onError?.(err);
    } finally {
      draining = false;
      if (!stopped && latestPose !== null) {
        queueMicrotask(drain);
      }
    }
  }

  return {
    setTargetCount(n) {
      targetCount = n;
    },
    push(pose) {
      if (stopped) return;
      receivedCount++;
      latestPose = pose;
      if (!draining) {
        if (typeof requestAnimationFrame === 'function') {
          requestAnimationFrame(() => drain());
        } else {
          queueMicrotask(drain);
        }
      }
    },
    stop() {
      stopped = true;
      latestPose = null;
    },
    getStats() {
      return {
        receivedCount,
        appliedCount,
        coalescedDropped: Math.max(0, receivedCount - appliedCount),
      };
    },
  };
}

function nextRequestId() {
  return BigInt(Date.now()) * 1000n + BigInt(Math.floor(Math.random() * 1000));
}

export {
  isAllowedExternalUrl,
  STATIC_COMPLEXES,
  AA3_TO_1,
  fnv1aHex,
  normalizeExportFormat,
  exportMimeType,
  exportFilename,
  exportMultiProteinFilename,
  AFFINITY_CSV_HEADERS,
  buildAffinityCsvBytes,
  toCoordTriples,
  toUint8Array,
  sanitizeIdentifier,
  detectReceptorFormat,
  detectLigandFormat,
  normalizeCoordsArg,
  decodeTopologyPayload,
  parseMmcifAtoms,
  buildPdbTextFromAtoms,
  parsePdbForFallback,
  finalizeParsedLigand,
  parseSdfRecords,
  parseMol2Records,
  buildCsvBytes,
  buildStoredZip,
  buildXlsxBytes,
  computeFallbackInteractions,
  buildFallbackInteractionDiagram2d,
  createLatestWinsDispatcher,
  nextRequestId,
};
