import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  STUDIO_STYLE_PRESETS,
  normalizeResidueKey,
  normalizeResidueOverrides,
  normalizeViewOptics,
  resolveCartoonQualitySpec,
} from '@kite-studio/scene';

const VDW_RADII = {
  H: 1.2, C: 1.7, N: 1.55, O: 1.52, F: 1.47,
  P: 1.8, S: 1.8, CL: 1.75, BR: 1.85, I: 1.98,
  ZN: 1.39, MG: 1.73, FE: 1.56, CA: 1.97,
};

const COV_RADII = {
  H: 0.31, C: 0.76, N: 0.71, O: 0.66, F: 0.57,
  P: 1.07, S: 1.05, CL: 1.02, BR: 1.2, I: 1.39,
};

export const METAL_ELEMENTS = new Set([
  'ZN', 'MG', 'FE', 'CU', 'CA', 'MN', 'CO', 'NI', 'FE2', 'CU1',
]);

export const CPK_COLORS = {
  C: 0x3b4452, N: 0x2b6cb0, O: 0xd9383a, S: 0xd4a017,
  F: 0x2ecc71, CL: 0x1abc9c, P: 0xe67e22, H: 0xe2e8f0,
};

export const PRESET_DEFINITIONS = STUDIO_STYLE_PRESETS;

export const COMPLEX_CONFIGS = {
  '2HYY': {
    file: './data/2HYY.pdb',
    ligandRes: 'STI',
    title: 'Human ABL1 Kinase + Imatinib (2HYY)',
    surfaceChainFilter: null,
    fullSurfaceChains: ['A'],
    cameraDir: [-0.389, 0.466, 0.795],
    cameraUp: [0.0, 1.0, 0.0],
    cameraDist: 70.0,
    targetUpShift: 2.0,
    targetRightShift: 1.5,
    carveMode: 'pocket_window',
    windowFrontOffset: 1.6,
    windowRadius: 10.2,
    rearSealOffset: -6.8,
    hideSingleChainRibbon: true,
    pocketRadius: 4.8,
  },
  '3HTB': {
    file: './data/3HTB.pdb',
    ligandRes: 'JZ4',
    title: 'T4 Lysozyme L99A + 2-Propylphenol (3HTB)',
    surfaceChainFilter: null,
    fullSurfaceChains: ['A'],
    cameraDir: [0.82, -0.25, 0.52],
    cameraUp: [0.0, 1.0, 0.0],
    cameraDist: 64.0,
    targetUpShift: 5.6,
    targetRightShift: 5.8,
    carveMode: 'pocket_window',
    windowFrontOffset: 2.0,
    windowRadius: 7.2,
    rearSealOffset: -5.4,
    hideSingleChainRibbon: true,
    pocketRadius: 4.6,
  },
  '4DFR': {
    file: './data/4DFR.pdb',
    ligandRes: 'MTX',
    title: 'E. coli DHFR + Methotrexate (4DFR)',
    surfaceChainFilter: null,
    fullSurfaceChains: ['B'],
    cameraDir: [0.481, -0.142, -0.865],
    cameraUp: [0.0, 1.0, 0.0],
    cameraDist: 58.0,
    targetUpShift: 1.2,
    targetRightShift: 0.8,
    carveMode: 'pocket_window',
    windowFrontOffset: 1.8,
    windowRadius: 8.8,
    rearSealOffset: -6.2,
    hideSingleChainRibbon: true,
    pocketRadius: 4.6,
  },
};

/**
 * Computes protein bounding sphere & physically invariant studio lighting rig scale
 * so lights, shadow frustums, and camera clip bounds auto-fit any loaded protein size.
 *
 * @param {{ proteinAtoms?: Array<object>, ligandAtoms?: Array<object>, metalAtoms?: Array<object> }} parsed
 */
export function computeProteinStageMetrics(parsed) {
  const groups = [
    Array.isArray(parsed?.proteinAtoms) ? parsed.proteinAtoms : [],
    Array.isArray(parsed?.ligandAtoms) ? parsed.ligandAtoms : [],
    Array.isArray(parsed?.metalAtoms) ? parsed.metalAtoms : [],
  ];
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  let count = 0;

  for (const list of groups) {
    for (const a of list) {
      const x = Number(a?.x);
      const y = Number(a?.y);
      const z = Number(a?.z);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
      count += 1;
    }
  }

  if (count === 0) {
    return {
      center: [0, 0, 0],
      radius: 22.0,
      rigScale: 1.0,
      shadowHalf: 28,
      shadowFar: 154,
      recommendedCameraDist: 52,
    };
  }

  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  let maxR2 = 0;
  for (const list of groups) {
    for (const a of list) {
      const x = Number(a?.x);
      const y = Number(a?.y);
      const z = Number(a?.z);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      const dx = x - cx;
      const dy = y - cy;
      const dz = z - cz;
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > maxR2) maxR2 = r2;
    }
  }

  const radius = Math.max(14.0, Math.sqrt(maxR2) + 2.2);
  const rigScale = Math.round(Math.max(0.85, radius / 22.0) * 1000) / 1000;
  const shadowHalf = Math.max(24, Math.ceil(radius * 1.35));
  const shadowFar = Math.max(140, Math.ceil(radius * 7.0));
  const recommendedCameraDist = Math.max(36, Math.min(260, Math.round(radius * 2.35)));
  return {
    center: [
      Math.round(cx * 1000) / 1000,
      Math.round(cy * 1000) / 1000,
      Math.round(cz * 1000) / 1000,
    ],
    radius: Math.round(radius * 100) / 100,
    rigScale,
    shadowHalf,
    shadowFar,
    recommendedCameraDist,
  };
}

export function buildDynamicComplexConfig(complexKey, parsed) {
  const stageMetrics = computeProteinStageMetrics(parsed);
  const hasLigand = Boolean(parsed?.ligandAtoms?.length);
  let cameraDist;
  if (hasLigand) {
    let maxR = 16;
    for (const a of parsed.ligandAtoms) {
      const r = Math.hypot(a.x || 0, a.y || 0, a.z || 0);
      if (r > maxR) maxR = r;
    }
    cameraDist = Math.max(36, Math.min(88, Math.round(maxR * 2.4)));
  } else {
    cameraDist = stageMetrics.recommendedCameraDist;
  }
  return {
    file: null,
    ligandRes: parsed?.ligandAtoms?.[0]?.resName || 'LIG',
    title: String(complexKey || 'Uploaded Complex'),
    surfaceChainFilter: null,
    fullSurfaceChains: [...(parsed?.chains?.keys() || [])],
    cameraDir: [0.55, -0.18, 0.82],
    cameraUp: [0.0, 1.0, 0.0],
    cameraDist,
    targetUpShift: 0.0,
    targetRightShift: 0.0,
    carveMode: 'none',
    pocketRadius: 5.0,
    isDynamic: true,
    stageMetrics,
  };
}

const WATER_RES_NAMES = new Set(['HOH', 'WAT', 'DOD', 'SOL', 'TIP', 'TIP3']);
const COMMON_SOLVENT_IONS = new Set([
  'SO4', 'PO4', 'GOL', 'EDO', 'PEG', 'DMS', 'DMSO', 'ACT', 'ACE', 'FMT',
  'CL', 'BR', 'NA', 'K', 'IOD', 'NO3', 'MPD', 'MES', 'TRS', 'BME', 'CIT',
]);

export function parsePDB(pdbText, ligandResName) {
  const proteinAtoms = [];
  const ligandAtoms = [];
  const candidateHetGroups = new Map();
  const metalAtoms = [];
  const helices = [];
  const sheets = [];

  for (const line of pdbText.split(/\r?\n/)) {
    const rec = line.slice(0, 6).trim();
    if (rec === 'HELIX') {
      helices.push({
        chain: line[19]?.trim() || 'A',
        start: parseInt(line.slice(21, 25), 10),
        end: parseInt(line.slice(33, 37), 10),
      });
    } else if (rec === 'SHEET') {
      sheets.push({
        chain: line[21]?.trim() || 'A',
        start: parseInt(line.slice(22, 26), 10),
        end: parseInt(line.slice(33, 37), 10),
      });
    } else if (rec === 'ATOM' || rec === 'HETATM') {
      const altLoc = line[16] || ' ';
      if (altLoc !== ' ' && altLoc !== 'A') continue;
      const name = line.slice(12, 16).trim();
      const resName = line.slice(17, 20).trim();
      const chain = line[21]?.trim() || 'A';
      const resSeq = parseInt(line.slice(22, 26), 10);
      const x = parseFloat(line.slice(30, 38));
      const y = parseFloat(line.slice(38, 46));
      const z = parseFloat(line.slice(46, 54));
      let elem = line.slice(76, 78).trim().toUpperCase();
      if (!elem) elem = name.replace(/[^A-Za-z]/g, '').slice(0, 1).toUpperCase() || 'C';
      if (elem === 'H') continue;

      const atom = { rec, name, resName, chain, resSeq, x, y, z, elem };
      const upperRes = resName.toUpperCase();
      if (rec === 'ATOM') {
        proteinAtoms.push(atom);
      } else if (METAL_ELEMENTS.has(elem) || METAL_ELEMENTS.has(upperRes)) {
        metalAtoms.push(atom);
      } else if (ligandResName) {
        if (resName === ligandResName) ligandAtoms.push(atom);
      } else if (!WATER_RES_NAMES.has(upperRes)) {
        const key = `${chain}:${resName}:${resSeq}`;
        if (!candidateHetGroups.has(key)) {
          candidateHetGroups.set(key, { resName: upperRes, atoms: [] });
        }
        candidateHetGroups.get(key).atoms.push(atom);
      }
    }
  }

  if (!ligandResName && candidateHetGroups.size > 0) {
    let best = null;
    for (const grp of candidateHetGroups.values()) {
      const score = grp.atoms.length + (COMMON_SOLVENT_IONS.has(grp.resName) ? 0 : 1000);
      if (!best || score > best.score) {
        best = { score, atoms: grp.atoms };
      }
    }
    if (best) {
      for (const a of best.atoms) ligandAtoms.push(a);
    }
  }

  // Center the entire complex at the ligand centroid (else protein centroid for apo receptors)
  const center = new THREE.Vector3();
  const centerBasis = ligandAtoms.length > 0 ? ligandAtoms : proteinAtoms;
  for (const a of centerBasis) center.add(new THREE.Vector3(a.x, a.y, a.z));
  if (centerBasis.length > 0) center.divideScalar(centerBasis.length);

  for (const a of proteinAtoms) {
    a.x -= center.x; a.y -= center.y; a.z -= center.z;
  }
  for (const a of ligandAtoms) {
    a.x -= center.x; a.y -= center.y; a.z -= center.z;
  }
  for (const a of metalAtoms) {
    a.x -= center.x; a.y -= center.y; a.z -= center.z;
  }

  const ssType = (chain, resSeq) => {
    for (const h of helices) if (h.chain === chain && resSeq >= h.start && resSeq <= h.end) return 'H';
    for (const s of sheets) if (s.chain === chain && resSeq >= s.start && resSeq <= s.end) return 'E';
    return 'C';
  };

  const chains = new Map();
  for (const a of proteinAtoms) {
    if (a.name === 'CA') {
      if (!chains.has(a.chain)) chains.set(a.chain, []);
      chains.get(a.chain).push({
        pos: new THREE.Vector3(a.x, a.y, a.z),
        resSeq: a.resSeq,
        resName: a.resName,
        ss: ssType(a.chain, a.resSeq),
      });
    }
  }

  const oByRes = new Map();
  for (const a of proteinAtoms) {
    if (a.name === 'O') oByRes.set(`${a.chain}:${a.resSeq}`, new THREE.Vector3(a.x, a.y, a.z));
  }
  for (const [ch, list] of chains) {
    for (const item of list) {
      item.oPos = oByRes.get(`${ch}:${item.resSeq}`) || null;
    }
  }

  return { proteinAtoms, ligandAtoms, metalAtoms, chains, center, originalCentroid: center.clone() };
}

/**
 * Convert a Rust `kite-studio-core::ParsedComplex` JSON payload (already centered at ligand centroid)
 * into the canonical geometry structure consumed by StudioEngine.
 */
export function fromParsedComplex(parsedComplex, extraMetalAtoms = null) {
  const helices = parsedComplex.helices || [];
  const sheets = parsedComplex.sheets || [];

  const toAtom = (a) => ({
    rec: a.is_hetatm ? 'HETATM' : 'ATOM',
    name: a.id.atom_name,
    resName: a.id.res_name,
    chain: a.id.chain || 'A',
    resSeq: a.id.res_seq,
    x: a.x,
    y: a.y,
    z: a.z,
    elem: a.elem,
  });

  const proteinAtoms = (parsedComplex.protein_atoms || []).map(toAtom);
  const ligandAtoms = (parsedComplex.ligand_atoms || []).map(toAtom);

  const c = parsedComplex.centroid || parsedComplex.ligand_centroid || [0, 0, 0];
  const center = new THREE.Vector3(0, 0, 0);
  const originalCentroid = new THREE.Vector3(c[0] || 0, c[1] || 0, c[2] || 0);

  const rawMetals = Array.isArray(extraMetalAtoms)
    ? extraMetalAtoms
    : (parsedComplex.metal_atoms || []);
  const metalAtoms = rawMetals.map((m) => {
    const rawCoords = Array.isArray(m.coords) ? m.coords : [m.x ?? 0, m.y ?? 0, m.z ?? 0];
    const isCrystal = Array.isArray(m.coords) || m.coordsSpace === 'crystal';
    const mx = Number(rawCoords[0] || 0) - (isCrystal ? originalCentroid.x : 0);
    const my = Number(rawCoords[1] || 0) - (isCrystal ? originalCentroid.y : 0);
    const mz = Number(rawCoords[2] || 0) - (isCrystal ? originalCentroid.z : 0);
    const elem = String(m.elem || m.atom_name || m.name || 'ZN').trim().toUpperCase();
    return {
      rec: 'HETATM',
      name: m.atom_name || m.name || elem,
      resName: m.res_name || m.resName || elem,
      chain: m.chain || 'M',
      resSeq: Number(m.res_seq ?? m.resSeq ?? 1),
      x: mx,
      y: my,
      z: mz,
      elem,
    };
  });

  const ssType = (chain, resSeq) => {
    for (const h of helices) if (h.chain === chain && resSeq >= h.start && resSeq <= h.end) return 'H';
    for (const s of sheets) if (s.chain === chain && resSeq >= s.start && resSeq <= s.end) return 'E';
    return 'C';
  };

  const chains = new Map();
  for (const a of proteinAtoms) {
    if (a.name === 'CA') {
      if (!chains.has(a.chain)) chains.set(a.chain, []);
      chains.get(a.chain).push({
        pos: new THREE.Vector3(a.x, a.y, a.z),
        resSeq: a.resSeq,
        resName: a.resName,
        ss: ssType(a.chain, a.resSeq),
      });
    }
  }

  const oByRes = new Map();
  for (const a of proteinAtoms) {
    if (a.name === 'O') oByRes.set(`${a.chain}:${a.resSeq}`, new THREE.Vector3(a.x, a.y, a.z));
  }
  for (const [ch, list] of chains) {
    for (const item of list) {
      item.oPos = oByRes.get(`${ch}:${item.resSeq}`) || null;
    }
  }

  return { proteinAtoms, ligandAtoms, metalAtoms, chains, center, originalCentroid };
}

/**
 * Map streamed Float32Array or number[] coordinates (raw PDB world coords or origin-centered coords)
 * onto cloned ligand atom descriptors in the centered complex coordinate frame.
 */
export function mapLigandPoseCoords(baseLigandAtoms, coordsFloat32Array, complexCenter) {
  if (!baseLigandAtoms || !coordsFloat32Array) return [];
  const count = Math.min(baseLigandAtoms.length, Math.floor(coordsFloat32Array.length / 3));
  if (count === 0) return [];

  const cxRef = Array.isArray(complexCenter) ? (complexCenter[0] || 0) : (complexCenter?.x || 0);
  const cyRef = Array.isArray(complexCenter) ? (complexCenter[1] || 0) : (complexCenter?.y || 0);
  const czRef = Array.isArray(complexCenter) ? (complexCenter[2] || 0) : (complexCenter?.z || 0);

  // Detect whether incoming coords are in raw PDB space (near complexCenter) or already origin-centered
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < count; i++) {
    cx += coordsFloat32Array[i * 3];
    cy += coordsFloat32Array[i * 3 + 1];
    cz += coordsFloat32Array[i * 3 + 2];
  }
  cx /= count;
  cy /= count;
  cz /= count;

  const centerNorm = Math.hypot(cxRef, cyRef, czRef);
  const distToCenter = Math.hypot(cx - cxRef, cy - cyRef, cz - czRef);
  const distToOrigin = Math.hypot(cx, cy, cz);
  const subtractCenter = centerNorm > 1e-4 && distToCenter < distToOrigin;

  const ox = subtractCenter ? cxRef : 0;
  const oy = subtractCenter ? cyRef : 0;
  const oz = subtractCenter ? czRef : 0;

  const updated = new Array(count);
  for (let i = 0; i < count; i++) {
    const src = baseLigandAtoms[i];
    updated[i] = {
      ...src,
      x: coordsFloat32Array[i * 3] - ox,
      y: coordsFloat32Array[i * 3 + 1] - oy,
      z: coordsFloat32Array[i * 3 + 2] - oz,
    };
  }
  return updated;
}

function smoothMax(a, b, k = 1.25) {
  const h = Math.max(0, Math.min(1, 0.5 + (0.5 * (a - b)) / k));
  return b + (a - b) * h + k * h * (1 - h);
}

function ensureIndexedWithUV(rawGeo) {
  const geo = rawGeo.clone();
  if (!geo.index) {
    const count = geo.attributes.position.count;
    const idx = new Uint32Array(count);
    for (let i = 0; i < count; i++) idx[i] = i;
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
  }
  if (!geo.attributes.normal) geo.computeVertexNormals();
  const count = geo.attributes.position.count;
  if (!geo.attributes.uv) {
    const pos = geo.attributes.position;
    const uvs = new Float32Array(count * 2);
    for (let i = 0; i < count; i++) {
      uvs[i * 2] = pos.getX(i) * 0.05 + 0.5;
      uvs[i * 2 + 1] = pos.getY(i) * 0.05 + 0.5;
    }
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  }
  for (const key of Object.keys(geo.attributes)) {
    if (key !== 'position' && key !== 'normal' && key !== 'uv') {
      geo.deleteAttribute(key);
    }
  }
  return geo;
}

/**
 * Computes fast, deterministic per-vertex Cavity Ambient Occlusion combining:
 *  1) Rust exact Shrake-Rupley `vertexSasa` (macro pocket burial)
 *  2) 2-pass smoothed discrete vertex-normal concavity (micro crevice & cutaway lip AO)
 * Encoded as warm ceramic linear RGB vertex colors so WebGPU Path Tracer, WebGL2 PBR,
 * and exported `.glb` models share crisp sculpted pocket depth without muddy gray.
 *
 * @param {Float32Array} positions
 * @param {Float32Array} normals
 * @param {Uint32Array} indices
 * @param {Float32Array|number[]|null|undefined} vertexSasa
 * @param {number} [aoStrength=0.72]
 * @returns {Float32Array}
 */
export function computeSurfaceCavityAo(positions, normals, indices, vertexSasa = null, aoStrength = 0.72) {
  const vertCount = Math.floor((positions?.length || 0) / 3);
  const outCol = new Float32Array(vertCount * 3);
  if (vertCount === 0) return outCol;
  const strength = Number.isFinite(Number(aoStrength)) ? Math.min(1.0, Math.max(0.0, Number(aoStrength))) : 0;
  if (strength <= 0.005) {
    outCol.fill(1.0);
    return outCol;
  }

  const concav = new Float32Array(vertCount);
  const counts = new Uint16Array(vertCount);
  const triCount = Math.floor((indices?.length || 0) / 3);

  const accumEdge = (u, v) => {
    const u3 = u * 3;
    const v3 = v * 3;
    const dx = positions[v3] - positions[u3];
    const dy = positions[v3 + 1] - positions[u3 + 1];
    const dz = positions[v3 + 2] - positions[u3 + 2];
    const d = Math.hypot(dx, dy, dz);
    if (d <= 1e-5) return;
    // Positive dot means neighbor rises in front of u's outward normal -> u is inside a concave pocket.
    const proj = (dx * normals[u3] + dy * normals[u3 + 1] + dz * normals[u3 + 2]) / d;
    concav[u] += proj;
    counts[u] += 1;
  };

  for (let t = 0; t < triCount; t += 1) {
    const t3 = t * 3;
    const a = indices[t3];
    const b = indices[t3 + 1];
    const c = indices[t3 + 2];
    if (a >= vertCount || b >= vertCount || c >= vertCount) continue;
    accumEdge(a, b);
    accumEdge(b, a);
    accumEdge(b, c);
    accumEdge(c, b);
    accumEdge(c, a);
    accumEdge(a, c);
  }

  for (let i = 0; i < vertCount; i += 1) {
    if (counts[i] > 0) concav[i] /= counts[i];
  }

  // Two Laplacian smoothing passes across mesh rings for silky, facet-free cavity shading.
  const scratch = new Float32Array(vertCount);
  const sCounts = new Uint16Array(vertCount);
  for (let pass = 0; pass < 2; pass += 1) {
    scratch.fill(0);
    sCounts.fill(0);
    for (let t = 0; t < triCount; t += 1) {
      const t3 = t * 3;
      const a = indices[t3];
      const b = indices[t3 + 1];
      const c = indices[t3 + 2];
      if (a >= vertCount || b >= vertCount || c >= vertCount) continue;
      const va = concav[a];
      const vb = concav[b];
      const vc = concav[c];
      scratch[a] += vb + vc;
      sCounts[a] += 2;
      scratch[b] += va + vc;
      sCounts[b] += 2;
      scratch[c] += va + vb;
      sCounts[c] += 2;
    }
    for (let i = 0; i < vertCount; i += 1) {
      if (sCounts[i] > 0) {
        concav[i] = 0.35 * concav[i] + 0.65 * (scratch[i] / sCounts[i]);
      }
    }
  }

  const hasVertexSasa = Boolean(vertexSasa && vertexSasa.length >= vertCount);
  for (let i = 0; i < vertCount; i += 1) {
    const creviceOcc = Math.min(1.0, Math.max(0.0, (concav[i] + 0.04) * 3.4));
    let occ;
    if (hasVertexSasa) {
      const sasaVal = Number.isFinite(vertexSasa[i]) ? Math.min(1.0, Math.max(0.0, vertexSasa[i])) : 0.5;
      const macroOcc = Math.min(1.0, Math.max(0.0, (0.72 - sasaVal) / 0.72));
      occ = Math.min(1.0, Math.max(0.0, 0.55 * macroOcc + 0.60 * creviceOcc));
    } else {
      occ = Math.min(1.0, Math.max(0.0, creviceOcc * 1.15));
    }
    const s = Math.pow(occ, 0.92) * strength;
    const c3 = i * 3;
    // Warm ceramic-umber shadow tint (linear RGB) avoids cold muddy grey in beige SSS pockets.
    outCol[c3] = Math.max(0.45, 1.0 - s * 0.46);
    outCol[c3 + 1] = Math.max(0.38, 1.0 - s * 0.54);
    outCol[c3 + 2] = Math.max(0.32, 1.0 - s * 0.63);
  }
  return outCol;
}

/**
 * Converts an indexed Rust `MeshChunk` into an indexed Three.js `BufferGeometry`
 * (`position`, `normal`, `uv`, optional Cavity AO `color`, `index`) compatible with `three-gpu-pathtracer` BVH construction.
 * Keeping vertices indexed avoids ~6x non-indexed vertex duplication in WebGPU storage buffers.
 *
 * @param {{ positions: Float32Array|number[], normals: Float32Array|number[], vertexSasa?: Float32Array|number[], indices: Uint32Array|number[] }} meshChunk
 * @param {{ useSasaUv?: boolean, aoStrength?: number }} [options]
 * @returns {THREE.BufferGeometry}
 */
export function meshChunkToBufferGeometry(meshChunk, { useSasaUv = false, aoStrength = 0 } = {}) {
  const { positions, normals, vertexSasa, indices } = meshChunk || {};
  const vertCount = positions ? Math.floor(positions.length / 3) : 0;
  const idxCount = indices ? indices.length : 0;
  const triCount = Math.floor(idxCount / 3);
  const geo = new THREE.BufferGeometry();
  if (vertCount === 0 || triCount === 0) {
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(0), 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(0), 2));
    geo.setIndex(new THREE.BufferAttribute(new Uint32Array(0), 1));
    return geo;
  }

  const outPos = new Float32Array(vertCount * 3);
  const outNorm = new Float32Array(vertCount * 3);
  const outUv = new Float32Array(vertCount * 2);
  const hasSasa = Boolean(useSasaUv && vertexSasa && vertexSasa.length >= vertCount);

  for (let vi = 0; vi < vertCount; vi++) {
    const src3 = vi * 3;
    const rawX = positions[src3];
    const rawY = positions[src3 + 1];
    const rawZ = positions[src3 + 2];
    const wx = Number.isFinite(rawX) ? rawX : 0;
    const wy = Number.isFinite(rawY) ? rawY : 0;
    const wz = Number.isFinite(rawZ) ? rawZ : 0;
    outPos[src3] = wx;
    outPos[src3 + 1] = wy;
    outPos[src3 + 2] = wz;

    const nx = normals?.[src3] ?? 0;
    const ny = normals?.[src3 + 1] ?? 1;
    const nz = normals?.[src3 + 2] ?? 0;
    if (Number.isFinite(nx) && Number.isFinite(ny) && Number.isFinite(nz)) {
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen > 1e-6) {
        outNorm[src3] = nx / nLen;
        outNorm[src3 + 1] = ny / nLen;
        outNorm[src3 + 2] = nz / nLen;
      } else {
        outNorm[src3] = 0;
        outNorm[src3 + 1] = 1;
        outNorm[src3 + 2] = 0;
      }
    } else {
      outNorm[src3] = 0;
      outNorm[src3 + 1] = 1;
      outNorm[src3 + 2] = 0;
    }

    const dst2 = vi * 2;
    if (hasSasa) {
      const rawSasa = vertexSasa[vi];
      const sasaVal = Number.isFinite(rawSasa) ? rawSasa : 0.5;
      outUv[dst2] = Math.min(0.995, Math.max(0.005, sasaVal));
      outUv[dst2 + 1] = 0.5;
    } else {
      outUv[dst2] = (wx + wz * 0.45) * 0.06 + 0.5;
      outUv[dst2 + 1] = (wy + wz * 0.45) * 0.06 + 0.5;
    }
  }

  // Fresh Uint32 copy: MeshBVH sorts/mutates geometry.index in place during BVH construction.
  const usedIdxCount = triCount * 3;
  const outIdx = new Uint32Array(usedIdxCount);
  for (let i = 0; i < usedIdxCount; i++) {
    const rawIdx = indices[i];
    outIdx[i] = Number.isFinite(rawIdx) && rawIdx >= 0 && rawIdx < vertCount ? Math.trunc(rawIdx) : 0;
  }

  geo.setAttribute('position', new THREE.BufferAttribute(outPos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(outNorm, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(outUv, 2));
  if (!useSasaUv && Number(aoStrength) > 0.005) {
    const outCol = computeSurfaceCavityAo(outPos, outNorm, outIdx, vertexSasa, Number(aoStrength));
    geo.setAttribute('color', new THREE.BufferAttribute(outCol, 3));
  }
  geo.setIndex(new THREE.BufferAttribute(outIdx, 1));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

function edt1dWithArgmin(f, n, out, argmin, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    const qq = q * q;
    let s;
    while (true) {
      const r = v[k];
      s = ((f[q] + qq) - (f[r] + r * r)) / (2 * (q - r));
      if (s <= z[k]) {
        if (k === 0) break;
        k -= 1;
      } else {
        break;
      }
    }
    k += 1;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k += 1;
    const r = v[k];
    const d = q - r;
    out[q] = d * d + f[r];
    argmin[q] = r;
  }
}

function taubinScalarStep3d(src, dst, nx, ny, nz, weight) {
  const slice = nx * ny;
  const centerW = 1 - 0.875 * weight;
  const faceW = 0.0625 * weight;
  const edgeW = 0.03125 * weight;
  const cornerW = 0.015625 * weight;
  for (let iz = 1; iz < nz - 1; iz++) {
    const z0 = iz * slice;
    const zm = z0 - slice;
    const zp = z0 + slice;
    for (let iy = 1; iy < ny - 1; iy++) {
      const row0 = z0 + iy * nx;
      const rowm = zm + iy * nx;
      const rowp = zp + iy * nx;
      for (let ix = 1; ix < nx - 1; ix++) {
        const c = row0 + ix;
        const cZm = rowm + ix;
        const cZp = rowp + ix;
        const faces =
          src[c - 1] + src[c + 1] + src[c - nx] + src[c + nx] + src[cZm] + src[cZp];
        const edges =
          src[c - nx - 1] +
          src[c - nx + 1] +
          src[c + nx - 1] +
          src[c + nx + 1] +
          src[cZm - 1] +
          src[cZm + 1] +
          src[cZm - nx] +
          src[cZm + nx] +
          src[cZp - 1] +
          src[cZp + 1] +
          src[cZp - nx] +
          src[cZp + nx];
        const corners =
          src[cZm - nx - 1] +
          src[cZm - nx + 1] +
          src[cZm + nx - 1] +
          src[cZm + nx + 1] +
          src[cZp - nx - 1] +
          src[cZp - nx + 1] +
          src[cZp + nx - 1] +
          src[cZp + nx + 1];
        dst[c] = centerW * src[c] + faceW * faces + edgeW * edges + cornerW * corners;
      }
    }
  }
}

function smoothScalarField3d(field, scratch, nx, ny, nz, passes) {
  if (nx < 3 || ny < 3 || nz < 3 || passes <= 0) return;
  scratch.set(field);
  for (let p = 0; p < passes; p++) {
    taubinScalarStep3d(field, scratch, nx, ny, nz, 0.85);
    taubinScalarStep3d(scratch, field, nx, ny, nz, -0.87);
  }
}

/**
 * Watertight SES Connolly / SAS / vdW molecular surface via 3-pass Felzenszwalb 3D EDT,
 * Kuhn 6-tetrahedra Marching Tetrahedra, and Taubin smoothing (pure JS Vite-dev fallback).
 */
export function buildMolecularSurfaceGeometry(atoms, options = {}) {
  const {
    mode = 'ses',
    probeRadius = 1.4,
    resolution = 0.35,
    smoothPasses = 6,
    carveCenter = null,
    carveRadius = 0,
    carveHalfDir = null,
    carveHalfOffset = 0,
    useSasaUv = false,
    slice = null,
  } = options;

  if (!atoms || atoms.length === 0) {
    return meshChunkToBufferGeometry({ positions: [], normals: [], indices: [] });
  }

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let maxR = 1.7;
  for (const a of atoms) {
    const ar = VDW_RADII[a.elem] || 1.7;
    if (ar > maxR) maxR = ar;
    if (a.x < minX) minX = a.x; if (a.x > maxX) maxX = a.x;
    if (a.y < minY) minY = a.y; if (a.y > maxY) maxY = a.y;
    if (a.z < minZ) minZ = a.z; if (a.z > maxZ) maxZ = a.z;
  }

  const effProbe = mode === 'vdw' ? 0.0 : Math.min(3.0, Math.max(0.0, Number(probeRadius) || 1.4));
  const rawSpan = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
  const baseH = Math.min(1.0, Math.max(0.20, Number(resolution) || 0.35));
  const maxGridDim = baseH <= 0.24 ? 220 : baseH <= 0.30 ? 200 : baseH <= 0.40 ? 180 : 148;
  const h = Math.max(baseH, (rawSpan + 2 * (maxR + effProbe + 3.0)) / maxGridDim);
  const pad = maxR + effProbe + 3.5 * h;
  minX -= pad; minY -= pad; minZ -= pad;
  maxX += pad; maxY += pad; maxZ += pad;

  const nx = Math.ceil((maxX - minX) / h) + 1;
  const ny = Math.ceil((maxY - minY) / h) + 1;
  const nz = Math.ceil((maxZ - minZ) / h) + 1;
  const nTot = nx * ny * nz;
  const INF = 1.0e9;
  const phi = new Float32Array(nTot).fill(INF);
  const passes = Math.min(10, Math.max(0, Math.round(smoothPasses)));

  if (mode === 'vdw' || mode === 'sas') {
    const addProbe = mode === 'sas' ? effProbe : 0.0;
    for (const a of atoms) {
      const rad = (VDW_RADII[a.elem] || 1.7) + addProbe;
      const cut = rad + 2.5 * h;
      const x0 = Math.max(0, Math.floor((a.x - cut - minX) / h));
      const x1 = Math.min(nx - 1, Math.ceil((a.x + cut - minX) / h));
      const y0 = Math.max(0, Math.floor((a.y - cut - minY) / h));
      const y1 = Math.min(ny - 1, Math.ceil((a.y + cut - minY) / h));
      const z0 = Math.max(0, Math.floor((a.z - cut - minZ) / h));
      const z1 = Math.min(nz - 1, Math.ceil((a.z + cut - minZ) / h));
      for (let iz = z0; iz <= z1; iz++) {
        const dz = minZ + iz * h - a.z;
        const dz2 = dz * dz;
        const zOff = iz * nx * ny;
        for (let iy = y0; iy <= y1; iy++) {
          const dy = minY + iy * h - a.y;
          const dyz2 = dz2 + dy * dy;
          const yzOff = zOff + iy * nx;
          for (let ix = x0; ix <= x1; ix++) {
            const dx = minX + ix * h - a.x;
            const d = Math.sqrt(dyz2 + dx * dx) - rad;
            const idx = yzOff + ix;
            if (d < phi[idx]) phi[idx] = d;
          }
        }
      }
    }
    const fallbackPos = effProbe + 2.5 * h;
    for (let i = 0; i < nTot; i++) if (phi[i] > 1.0e8) phi[i] = fallbackPos;
  } else {
    const sasSdf = new Float32Array(nTot).fill(INF);
    const vdwSdf = new Float32Array(nTot).fill(INF);
    for (const a of atoms) {
      const ar = VDW_RADII[a.elem] || 1.7;
      const rs = ar + effProbe;
      const cut = rs + 2.2 * h;
      const x0 = Math.max(0, Math.floor((a.x - cut - minX) / h));
      const x1 = Math.min(nx - 1, Math.ceil((a.x + cut - minX) / h));
      const y0 = Math.max(0, Math.floor((a.y - cut - minY) / h));
      const y1 = Math.min(ny - 1, Math.ceil((a.y + cut - minY) / h));
      const z0 = Math.max(0, Math.floor((a.z - cut - minZ) / h));
      const z1 = Math.min(nz - 1, Math.ceil((a.z + cut - minZ) / h));
      for (let iz = z0; iz <= z1; iz++) {
        const dz = minZ + iz * h - a.z;
        const dz2 = dz * dz;
        const zOff = iz * nx * ny;
        for (let iy = y0; iy <= y1; iy++) {
          const dy = minY + iy * h - a.y;
          const dyz2 = dz2 + dy * dy;
          const yzOff = zOff + iy * nx;
          for (let ix = x0; ix <= x1; ix++) {
            const dx = minX + ix * h - a.x;
            const d = Math.sqrt(dyz2 + dx * dx);
            const idx = yzOff + ix;
            const sd = d - rs;
            if (sd < sasSdf[idx]) sasSdf[idx] = sd;
            const vd = d - ar;
            if (vd < vdwSdf[idx]) vdwSdf[idx] = vd;
          }
        }
      }
    }
    const dist2 = new Float32Array(nTot);
    for (let i = 0; i < nTot; i++) dist2[i] = sasSdf[i] > 0 ? 0 : INF;
    const nearX = new Uint16Array(nTot);
    const nearY = new Uint16Array(nTot);
    const nearZ = new Uint16Array(nTot);
    const maxN = Math.max(nx, ny, nz);
    const f = new Float64Array(maxN);
    const out = new Float64Array(maxN);
    const arg = new Int32Array(maxN);
    const v = new Int32Array(maxN);
    const z = new Float64Array(maxN + 1);

    for (let iz = 0; iz < nz; iz++) {
      const zOff = iz * nx * ny;
      for (let iy = 0; iy < ny; iy++) {
        const off = zOff + iy * nx;
        for (let ix = 0; ix < nx; ix++) f[ix] = dist2[off + ix];
        edt1dWithArgmin(f, nx, out, arg, v, z);
        for (let ix = 0; ix < nx; ix++) { dist2[off + ix] = out[ix]; nearX[off + ix] = arg[ix]; }
      }
    }
    for (let iz = 0; iz < nz; iz++) {
      const zOff = iz * nx * ny;
      for (let ix = 0; ix < nx; ix++) {
        for (let iy = 0; iy < ny; iy++) f[iy] = dist2[zOff + iy * nx + ix];
        edt1dWithArgmin(f, ny, out, arg, v, z);
        for (let iy = 0; iy < ny; iy++) { dist2[zOff + iy * nx + ix] = out[iy]; nearY[zOff + iy * nx + ix] = arg[iy]; }
      }
    }
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const xyOff = iy * nx + ix;
        for (let iz = 0; iz < nz; iz++) f[iz] = dist2[iz * nx * ny + xyOff];
        edt1dWithArgmin(f, nz, out, arg, v, z);
        for (let iz = 0; iz < nz; iz++) {
          const idx = iz * nx * ny + xyOff;
          dist2[idx] = out[iz];
          nearZ[idx] = arg[iz];
        }
      }
    }
    const outerClamp = effProbe + 2.5 * h;
    for (let iz = 0; iz < nz; iz++) {
      const zOff = iz * nx * ny;
      for (let iy = 0; iy < ny; iy++) {
        const yzOff = zOff + iy * nx;
        for (let ix = 0; ix < nx; ix++) {
          const idx = yzOff + ix;
          const sd = sasSdf[idx];
          if (sd > 0) {
            phi[idx] = Math.min(outerClamp, effProbe + (sd > 1.0e8 ? outerClamp : sd));
          } else {
            const uz = nearZ[idx];
            const uy = nearY[(uz * ny + iy) * nx + ix];
            const ux = nearX[(uz * ny + uy) * nx + ix];
            const uIdx = (uz * ny + uy) * nx + ux;
            const dU = Math.sqrt(Math.max(0, dist2[idx])) * h;
            const rawCu = sasSdf[uIdx];
            const cU = rawCu < 1.0e8 ? Math.max(0, Math.min(2 * h, rawCu)) : 0;
            const dSas = Math.max(0, dU - cU);
            phi[idx] = effProbe - dSas;
          }
        }
      }
    }
    const sesBlur = passes > 0 ? Math.min(4, Math.floor((passes + 1) / 2)) : 0;
    if (sesBlur > 0) smoothScalarField3d(phi, sasSdf, nx, ny, nz, sesBlur);
    for (let i = 0; i < nTot; i++) {
      if (vdwSdf[i] < phi[i]) phi[i] = vdwSdf[i];
    }
  }

  if (passes >= 4) {
    const phiBlur = passes >= 8 ? 2 : 1;
    const blurScratch = new Float32Array(nTot);
    smoothScalarField3d(phi, blurScratch, nx, ny, nz, phiBlur);
  }

  const rawSliceMode = String(slice?.mode || '').trim().toLowerCase();
  if (rawSliceMode && rawSliceMode !== 'none') {
    const sc = Array.isArray(slice?.center) && slice.center.length >= 3
      ? [Number(slice.center[0] || 0), Number(slice.center[1] || 0), Number(slice.center[2] || 0)]
      : [0, 0, 0];
    let sn = Array.isArray(slice?.normal) && slice.normal.length >= 3
      ? [Number(slice.normal[0] || 0), Number(slice.normal[1] || 0), Number(slice.normal[2] ?? 1)]
      : [0, 0, 1];
    if (rawSliceMode === 'plane-x') sn = [1, 0, 0];
    else if (rawSliceMode === 'plane-y') sn = [0, 1, 0];
    else if (rawSliceMode === 'plane-z') sn = [0, 0, 1];
    const nLen = Math.hypot(sn[0], sn[1], sn[2]) || 1;
    const nxV = sn[0] / nLen;
    const nyV = sn[1] / nLen;
    const nzV = sn[2] / nLen;
    const offset = Number.isFinite(Number(slice?.offset)) ? Number(slice.offset) : 0;
    const thickness = Number.isFinite(Number(slice?.thickness))
      ? Math.max(1.0, Math.min(160.0, Number(slice.thickness)))
      : 14.0;
    const invert = Boolean(slice?.invert);

    if (
      rawSliceMode === 'plane' ||
      rawSliceMode === 'view-plane' ||
      rawSliceMode === 'plane-x' ||
      rawSliceMode === 'plane-y' ||
      rawSliceMode === 'plane-z'
    ) {
      for (let iz = 1; iz < nz - 1; iz++) {
        const dz = (minZ + iz * h - sc[2]) * nzV;
        const zOff = iz * nx * ny;
        for (let iy = 1; iy < ny - 1; iy++) {
          const dyz = dz + (minY + iy * h - sc[1]) * nyV;
          const yzOff = zOff + iy * nx;
          for (let ix = 1; ix < nx - 1; ix++) {
            const rawD = dyz + (minX + ix * h - sc[0]) * nxV - offset;
            const cutPhi = invert ? -rawD : rawD;
            const idx = yzOff + ix;
            phi[idx] = smoothMax(phi[idx], cutPhi, 0.45);
          }
        }
      }
    } else if (rawSliceMode === 'slab' || rawSliceMode === 'view-slab') {
      const halfT = 0.5 * thickness;
      for (let iz = 1; iz < nz - 1; iz++) {
        const dz = (minZ + iz * h - sc[2]) * nzV;
        const zOff = iz * nx * ny;
        for (let iy = 1; iy < ny - 1; iy++) {
          const dyz = dz + (minY + iy * h - sc[1]) * nyV;
          const yzOff = zOff + iy * nx;
          for (let ix = 1; ix < nx - 1; ix++) {
            const d = dyz + (minX + ix * h - sc[0]) * nxV - offset;
            const cutPhi = invert ? halfT - Math.abs(d) : Math.abs(d) - halfT;
            const idx = yzOff + ix;
            phi[idx] = smoothMax(phi[idx], cutPhi, 0.45);
          }
        }
      }
    } else if (rawSliceMode === 'sphere' || rawSliceMode === 'pocket-sphere') {
      const r = Math.max(2.0, thickness);
      const sx = sc[0] + nxV * offset;
      const sy = sc[1] + nyV * offset;
      const sz = sc[2] + nzV * offset;
      for (let iz = 1; iz < nz - 1; iz++) {
        const wz = minZ + iz * h - sz;
        const dz2 = wz * wz;
        const zOff = iz * nx * ny;
        for (let iy = 1; iy < ny - 1; iy++) {
          const wy = minY + iy * h - sy;
          const dyz2 = dz2 + wy * wy;
          const yzOff = zOff + iy * nx;
          for (let ix = 1; ix < nx - 1; ix++) {
            const wx = minX + ix * h - sx;
            const dist = Math.sqrt(dyz2 + wx * wx);
            const cutPhi = invert ? dist - r : r - dist;
            const idx = yzOff + ix;
            phi[idx] = smoothMax(phi[idx], cutPhi, 0.45);
          }
        }
      }
    }
  } else if (carveHalfDir) {
    const dir = new THREE.Vector3(...carveHalfDir).normalize();
    for (let iz = 1; iz < nz - 1; iz++) {
      const wz = minZ + iz * h;
      const zOff = iz * nx * ny;
      for (let iy = 1; iy < ny - 1; iy++) {
        const wy = minY + iy * h;
        const yzOff = zOff + iy * nx;
        for (let ix = 1; ix < nx - 1; ix++) {
          const wx = minX + ix * h;
          const cutPhi = wx * dir.x + wy * dir.y + wz * dir.z - carveHalfOffset;
          const idx = yzOff + ix;
          phi[idx] = smoothMax(phi[idx], cutPhi, 1.25);
        }
      }
    }
  } else if (carveCenter && carveRadius > 0) {
    for (let iz = 1; iz < nz - 1; iz++) {
      const wz = minZ + iz * h - carveCenter[2];
      const dz2 = wz * wz;
      const zOff = iz * nx * ny;
      for (let iy = 1; iy < ny - 1; iy++) {
        const wy = minY + iy * h - carveCenter[1];
        const dyz2 = dz2 + wy * wy;
        const yzOff = zOff + iy * nx;
        for (let ix = 1; ix < nx - 1; ix++) {
          const wx = minX + ix * h - carveCenter[0];
          const cutPhi = carveRadius - Math.sqrt(dyz2 + wx * wx);
          const idx = yzOff + ix;
          phi[idx] = smoothMax(phi[idx], cutPhi, 1.25);
        }
      }
    }
  }

  // Watertight Kuhn 6-tetrahedra Marching Tetrahedra
  const CORNER_OFFSETS = [
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
  ];
  const KUHN_TETS = [
    [0, 1, 3, 7], [0, 1, 7, 5], [0, 2, 6, 7],
    [0, 2, 7, 3], [0, 4, 5, 7], [0, 4, 7, 6],
  ];
  const positions = [];
  const indices = [];
  const edgeToVert = new Map();
  const cIds = new Int32Array(8);
  const cPhis = new Float32Array(8);
  const cPts = Array.from({ length: 8 }, () => [0, 0, 0]);
  const strideZ = nx * ny;

  const getVert = (ci, cj) => {
    const idA = cIds[ci];
    const idB = cIds[cj];
    const lo = idA < idB ? idA : idB;
    const hi = idA < idB ? idB : idA;
    const key = lo * nTot + hi;
    const cached = edgeToVert.get(key);
    if (cached !== undefined) return cached;
    const pa = cPhis[ci];
    const pb = cPhis[cj];
    const denom = pa - pb;
    const t = Math.abs(denom) > 1e-7 ? Math.min(0.99, Math.max(0.01, pa / denom)) : 0.5;
    const vIdx = positions.length / 3;
    const pA = cPts[ci];
    const pB = cPts[cj];
    positions.push(
      pA[0] + (pB[0] - pA[0]) * t,
      pA[1] + (pB[1] - pA[1]) * t,
      pA[2] + (pB[2] - pA[2]) * t
    );
    edgeToVert.set(key, vIdx);
    return vIdx;
  };

  const dotTriOut = (a, b, c, odx, ody, odz) => {
    const pa = a * 3, pb = b * 3, pc = c * 3;
    const e1x = positions[pb] - positions[pa], e1y = positions[pb + 1] - positions[pa + 1], e1z = positions[pb + 2] - positions[pa + 2];
    const e2x = positions[pc] - positions[pa], e2y = positions[pc + 1] - positions[pa + 1], e2z = positions[pc + 2] - positions[pa + 2];
    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    return cx * odx + cy * ody + cz * odz;
  };

  const inside = new Int32Array(4);
  const outside = new Int32Array(4);
  for (let cz = 0; cz < nz - 1; cz++) {
    for (let cy = 0; cy < ny - 1; cy++) {
      for (let cx = 0; cx < nx - 1; cx++) {
        let negCount = 0;
        for (let c = 0; c < 8; c++) {
          const ix = cx + CORNER_OFFSETS[c][0];
          const iy = cy + CORNER_OFFSETS[c][1];
          const iz = cz + CORNER_OFFSETS[c][2];
          const id = iz * strideZ + iy * nx + ix;
          const pv = phi[id];
          cIds[c] = id;
          cPhis[c] = pv;
          if (pv < 0) negCount++;
          cPts[c][0] = minX + ix * h;
          cPts[c][1] = minY + iy * h;
          cPts[c][2] = minZ + iz * h;
        }
        if (negCount === 0 || negCount === 8) continue;

        for (let tIdx = 0; tIdx < 6; tIdx++) {
          const tet = KUHN_TETS[tIdx];
          let nIn = 0, nOut = 0;
          for (let j = 0; j < 4; j++) {
            const c = tet[j];
            if (cPhis[c] < 0) inside[nIn++] = c;
            else outside[nOut++] = c;
          }
          if (nIn === 0 || nIn === 4) continue;
          if (nIn === 1) {
            const i0 = inside[0], o0 = outside[0], o1 = outside[1], o2 = outside[2];
            const e0 = getVert(i0, o0), e1 = getVert(i0, o1), e2 = getVert(i0, o2);
            const odx = cPts[o0][0] - cPts[i0][0], ody = cPts[o0][1] - cPts[i0][1], odz = cPts[o0][2] - cPts[i0][2];
            if (dotTriOut(e0, e1, e2, odx, ody, odz) >= 0) indices.push(e0, e1, e2);
            else indices.push(e0, e2, e1);
          } else if (nIn === 3) {
            const o0 = outside[0], i0 = inside[0], i1 = inside[1], i2 = inside[2];
            const e0 = getVert(i0, o0), e1 = getVert(i1, o0), e2 = getVert(i2, o0);
            const odx = cPts[o0][0] - cPts[i0][0], ody = cPts[o0][1] - cPts[i0][1], odz = cPts[o0][2] - cPts[i0][2];
            if (dotTriOut(e0, e1, e2, odx, ody, odz) >= 0) indices.push(e0, e1, e2);
            else indices.push(e0, e2, e1);
          } else {
            const i0 = inside[0], i1 = inside[1], o0 = outside[0], o1 = outside[1];
            const a = getVert(i0, o0), b = getVert(i0, o1), c = getVert(i1, o1), d = getVert(i1, o0);
            const odx = cPts[o0][0] + cPts[o1][0] - cPts[i0][0] - cPts[i1][0];
            const ody = cPts[o0][1] + cPts[o1][1] - cPts[i0][1] - cPts[i1][1];
            const odz = cPts[o0][2] + cPts[o1][2] - cPts[i0][2] - cPts[i1][2];
            if (dotTriOut(a, b, c, odx, ody, odz) >= 0) indices.push(a, b, c, a, c, d);
            else indices.push(a, c, b, a, d, c);
          }
        }
      }
    }
  }

  const posF32 = Float32Array.from(positions);
  const idxU32 = Uint32Array.from(indices);
  const vertCount = posF32.length / 3;
  let uniqueAdj = null;
  if (passes > 0 && vertCount > 0 && idxU32.length > 0) {
    const adj = Array.from({ length: vertCount }, () => []);
    for (let i = 0; i < idxU32.length; i += 3) {
      const a = idxU32[i], b = idxU32[i + 1], c = idxU32[i + 2];
      adj[a].push(b, c);
      adj[b].push(a, c);
      adj[c].push(a, b);
    }
    uniqueAdj = adj.map((list) => Array.from(new Set(list)));
    const origPos = new Float32Array(posF32);
    const scratch = new Float32Array(posF32.length);
    const maxDisp = Math.min(0.85, 0.30 + 0.055 * passes) * h;
    const maxDisp2 = maxDisp * maxDisp;
    const step = (src, dst, factor) => {
      for (let vi = 0; vi < vertCount; vi++) {
        const nbrs = uniqueAdj[vi];
        const v3 = vi * 3;
        if (nbrs.length === 0) {
          dst[v3] = src[v3]; dst[v3 + 1] = src[v3 + 1]; dst[v3 + 2] = src[v3 + 2];
          continue;
        }
        let ax = 0, ay = 0, az = 0;
        for (let k = 0; k < nbrs.length; k++) {
          const n3 = nbrs[k] * 3;
          ax += src[n3]; ay += src[n3 + 1]; az += src[n3 + 2];
        }
        const invK = 1 / nbrs.length;
        let nxP = src[v3] + factor * (ax * invK - src[v3]);
        let nyP = src[v3 + 1] + factor * (ay * invK - src[v3 + 1]);
        let nzP = src[v3 + 2] + factor * (az * invK - src[v3 + 2]);
        const dx = nxP - origPos[v3];
        const dy = nyP - origPos[v3 + 1];
        const dz = nzP - origPos[v3 + 2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > maxDisp2) {
          const s = maxDisp / Math.sqrt(d2);
          nxP = origPos[v3] + dx * s;
          nyP = origPos[v3 + 1] + dy * s;
          nzP = origPos[v3 + 2] + dz * s;
        }
        dst[v3] = nxP; dst[v3 + 1] = nyP; dst[v3 + 2] = nzP;
      }
    };
    for (let p = 0; p < passes; p++) {
      step(posF32, scratch, 0.50);
      step(scratch, posF32, -0.52);
    }
  }

  const normF32 = new Float32Array(posF32.length);
  for (let i = 0; i < idxU32.length; i += 3) {
    const i0 = idxU32[i] * 3, i1 = idxU32[i + 1] * 3, i2 = idxU32[i + 2] * 3;
    const e1x = posF32[i1] - posF32[i0], e1y = posF32[i1 + 1] - posF32[i0 + 1], e1z = posF32[i1 + 2] - posF32[i0 + 2];
    const e2x = posF32[i2] - posF32[i0], e2y = posF32[i2 + 1] - posF32[i0 + 1], e2z = posF32[i2 + 2] - posF32[i0 + 2];
    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    normF32[i0] += cx; normF32[i0 + 1] += cy; normF32[i0 + 2] += cz;
    normF32[i1] += cx; normF32[i1 + 1] += cy; normF32[i1 + 2] += cz;
    normF32[i2] += cx; normF32[i2 + 1] += cy; normF32[i2 + 2] += cz;
  }
  for (let i = 0; i < normF32.length; i += 3) {
    const len = Math.hypot(normF32[i], normF32[i + 1], normF32[i + 2]) || 1;
    normF32[i] /= len; normF32[i + 1] /= len; normF32[i + 2] /= len;
  }
  if (passes >= 2 && vertCount > 0) {
    const samplePhi = (x, y, z) => {
      const fx = (x - minX) / h;
      const fy = (y - minY) / h;
      const fz = (z - minZ) / h;
      if (fx < 0 || fy < 0 || fz < 0 || fx >= nx - 1 || fy >= ny - 1 || fz >= nz - 1) return 10;
      const x0 = Math.floor(fx), y0 = Math.floor(fy), z0 = Math.floor(fz);
      const tx = fx - x0, ty = fy - y0, tz = fz - z0;
      const b = z0 * strideZ + y0 * nx + x0;
      const c00 = phi[b] * (1 - tx) + phi[b + 1] * tx;
      const c10 = phi[b + nx] * (1 - tx) + phi[b + nx + 1] * tx;
      const c01 = phi[b + strideZ] * (1 - tx) + phi[b + strideZ + 1] * tx;
      const c11 = phi[b + strideZ + nx] * (1 - tx) + phi[b + strideZ + nx + 1] * tx;
      return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz;
    };
    const eps = 0.5 * h;
    for (let vi = 0; vi < vertCount; vi++) {
      const v3 = vi * 3;
      const px = posF32[v3], py = posF32[v3 + 1], pz = posF32[v3 + 2];
      const gx = samplePhi(px + eps, py, pz) - samplePhi(px - eps, py, pz);
      const gy = samplePhi(px, py + eps, pz) - samplePhi(px, py - eps, pz);
      const gz = samplePhi(px, py, pz + eps) - samplePhi(px, py, pz - eps);
      const glen = Math.hypot(gx, gy, gz);
      if (glen > 1e-4) {
        const gnx = gx / glen, gny = gy / glen, gnz = gz / glen;
        const nxM = normF32[v3], nyM = normF32[v3 + 1], nzM = normF32[v3 + 2];
        if (gnx * nxM + gny * nyM + gnz * nzM > 0.2) {
          const bx = 0.75 * gnx + 0.25 * nxM;
          const by = 0.75 * gny + 0.25 * nyM;
          const bz = 0.75 * gnz + 0.25 * nzM;
          const blen = Math.hypot(bx, by, bz) || 1;
          normF32[v3] = bx / blen; normF32[v3 + 1] = by / blen; normF32[v3 + 2] = bz / blen;
        }
      }
    }
  }
  if (uniqueAdj) {
    const nScratch = new Float32Array(normF32.length);
    const smoothNormPass = (src, dst) => {
      for (let vi = 0; vi < vertCount; vi++) {
        const nbrs = uniqueAdj[vi];
        const v3 = vi * 3;
        let bx = src[v3], by = src[v3 + 1], bz = src[v3 + 2];
        if (nbrs.length > 0) {
          let ax = 0, ay = 0, az = 0;
          for (let k = 0; k < nbrs.length; k++) {
            const n3 = nbrs[k] * 3;
            ax += src[n3]; ay += src[n3 + 1]; az += src[n3 + 2];
          }
          const invK = 1 / nbrs.length;
          bx = 0.55 * src[v3] + 0.45 * ax * invK;
          by = 0.55 * src[v3 + 1] + 0.45 * ay * invK;
          bz = 0.55 * src[v3 + 2] + 0.45 * az * invK;
        }
        const len = Math.hypot(bx, by, bz) || 1;
        dst[v3] = bx / len; dst[v3 + 1] = by / len; dst[v3 + 2] = bz / len;
      }
    };
    const normPasses = Math.min(3, Math.max(1, Math.floor(passes / 3)));
    for (let np = 0; np < normPasses; np++) {
      smoothNormPass(normF32, nScratch);
      normF32.set(nScratch);
    }
  }

  const fallbackSasa = useSasaUv ? new Float32Array(vertCount).fill(0.5) : null;
  const aoStrength = Number(options.aoStrength ?? 0);
  return meshChunkToBufferGeometry(
    { positions: posF32, normals: normF32, vertexSasa: fallbackSasa, indices: idxU32 },
    { useSasaUv, aoStrength }
  );
}

/**
 * Compatibility alias delegating to the watertight EDT/Marching-Tetrahedra surface builder.
 */
export function buildGaussianSurfaceGeometry(atoms, options = {}) {
  return buildMolecularSurfaceGeometry(atoms, options);
}

function buildSingleRibbonSegment(seg, options = {}) {
  if (!seg || seg.length === 0) return null;
  const qual = resolveCartoonQualitySpec(options.quality);
  const smoothRaw = Number(options.smoothness);
  const smooth = Number.isFinite(smoothRaw) ? Math.max(0, Math.min(10, Math.round(smoothRaw))) : 5;
  if (seg.length === 1) {
    const sphW = Math.max(8, Math.round(qual.ringSegs * 0.6));
    const sphH = Math.max(6, Math.round(qual.ringSegs * 0.5));
    return makeSphereAt(seg[0].pos, 0.38, sphW, sphH);
  }

  const smoothedPts = seg.map((r) => r.pos.clone());
  const sheetPasses = Math.round(smooth * 0.6);
  const coilPasses = smooth >= 3 ? Math.round((smooth - 2) * 0.5) : 0;
  const maxBackbonePasses = Math.max(sheetPasses, coilPasses);
  for (let pass = 0; pass < maxBackbonePasses; pass++) {
    const prev = smoothedPts.map((p) => p.clone());
    for (let i = 1; i < seg.length - 1; i++) {
      const ss = seg[i].ss;
      if (ss === 'E' && pass < sheetPasses) {
        smoothedPts[i].set(
          (prev[i - 1].x + 2 * prev[i].x + prev[i + 1].x) * 0.25,
          (prev[i - 1].y + 2 * prev[i].y + prev[i + 1].y) * 0.25,
          (prev[i - 1].z + 2 * prev[i].z + prev[i + 1].z) * 0.25
        );
      } else if (ss !== 'H' && ss !== 'E' && pass < coilPasses) {
        smoothedPts[i].set(
          prev[i - 1].x * 0.20 + prev[i].x * 0.60 + prev[i + 1].x * 0.20,
          prev[i - 1].y * 0.20 + prev[i].y * 0.60 + prev[i + 1].y * 0.20,
          prev[i - 1].z * 0.20 + prev[i].z * 0.60 + prev[i + 1].z * 0.20
        );
      }
    }
  }

  const curve = new THREE.CatmullRomCurve3(smoothedPts, false, 'centripetal', 0.5);
  const subPerRes = qual.subPerRes;
  const totalSteps = Math.max(subPerRes, (seg.length - 1) * subPerRes);
  const ringSegs = qual.ringSegs;
  const normalLerp = 0.38 - (smooth / 10) * 0.22;

  const frames = [];
  let prevNormal = new THREE.Vector3(0, 1, 0);

  for (let i = 0; i <= totalSteps; i++) {
    const t = i / totalSteps;
    const p = curve.getPoint(t);
    const tangent = curve.getTangent(t).normalize();

    const resIdx = Math.min(seg.length - 1, Math.round(t * (seg.length - 1)));
    const ss = seg[resIdx].ss;

    const desiredN = prevNormal.clone();
    const oPos = seg[resIdx].oPos;
    if (oPos && (ss === 'H' || ss === 'E')) {
      const toO = new THREE.Vector3().subVectors(oPos, seg[resIdx].pos).normalize();
      if (toO.dot(prevNormal) < 0 && ss === 'E') toO.negate();
      desiredN.lerp(toO, normalLerp).normalize();
    }
    const normal = desiredN.clone().addScaledVector(tangent, -desiredN.dot(tangent));
    if (normal.lengthSq() < 1e-6) {
      normal.set(1, 0, 0).cross(tangent);
    }
    normal.normalize();
    const binormal = new THREE.Vector3().crossVectors(tangent, normal).normalize();
    prevNormal = normal;

    let targetW = 0.34;
    let targetH = 0.34;
    if (ss === 'H') {
      targetW = 1.24;
      targetH = 0.30;
    } else if (ss === 'E') {
      targetW = 1.18;
      targetH = 0.24;
    }
    frames.push({ p, tangent, normal, binormal, w: targetW, h: targetH });
  }

  const frameNormalPasses = smooth >= 4 ? Math.floor((smooth - 2) / 2) : 0;
  for (let pass = 0; pass < frameNormalPasses; pass++) {
    const ns = frames.map((f) => f.normal.clone());
    for (let i = 1; i < frames.length - 1; i++) {
      const avgN = new THREE.Vector3()
        .addScaledVector(ns[i - 1], 0.25)
        .addScaledVector(ns[i], 0.5)
        .addScaledVector(ns[i + 1], 0.25);
      const t = frames[i].tangent;
      avgN.addScaledVector(t, -avgN.dot(t));
      if (avgN.lengthSq() > 1e-6) {
        avgN.normalize();
        frames[i].normal = avgN;
        frames[i].binormal = new THREE.Vector3().crossVectors(t, avgN).normalize();
      }
    }
  }

  const widthPasses = 1 + Math.round(smooth * 1.1);
  for (let pass = 0; pass < widthPasses; pass++) {
    const ws = frames.map((f) => f.w);
    const hs = frames.map((f) => f.h);
    for (let i = 1; i < frames.length - 1; i++) {
      frames[i].w = (ws[i - 1] + 2 * ws[i] + ws[i + 1]) * 0.25;
      frames[i].h = (hs[i - 1] + 2 * hs[i] + hs[i + 1]) * 0.25;
    }
  }

  const positions = [];
  const uvs = [];
  const indices = [];
  const profileExp = 0.62 + (smooth / 10) * 0.34;

  for (let i = 0; i < frames.length; i++) {
    const { p, normal, binormal, w, h } = frames[i];
    let endScale = 1.0;
    if (i === 0 || i === frames.length - 1) endScale = 0.002;
    else if (i === 1 || i === frames.length - 2) endScale = 0.65;

    for (let j = 0; j <= ringSegs; j++) {
      const ang = (j / ringSegs) * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const sw = Math.sign(ca) * Math.pow(Math.abs(ca), profileExp) * w * endScale;
      const sh = Math.sign(sa) * Math.pow(Math.abs(sa), profileExp) * h * endScale;
      const vx = p.x + normal.x * sw + binormal.x * sh;
      const vy = p.y + normal.y * sw + binormal.y * sh;
      const vz = p.z + normal.z * sw + binormal.z * sh;
      positions.push(vx, vy, vz);
      uvs.push((i / frames.length) * 10, j / ringSegs);
    }
  }

  const stride = ringSegs + 1;
  for (let i = 0; i < frames.length - 1; i++) {
    for (let j = 0; j < ringSegs; j++) {
      const a = i * stride + j;
      const b = (i + 1) * stride + j;
      const c = (i + 1) * stride + (j + 1);
      const d = i * stride + (j + 1);
      indices.push(a, d, b, b, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  const posAttr = geo.attributes.position;
  const nrmAttr = geo.attributes.normal;
  let outwardDot = 0;
  const midI = Math.floor(frames.length / 2);
  const centerP = frames[midI].p;
  for (let j = 0; j < ringSegs; j++) {
    const idx = midI * stride + j;
    outwardDot +=
      (posAttr.getX(idx) - centerP.x) * nrmAttr.getX(idx) +
      (posAttr.getY(idx) - centerP.y) * nrmAttr.getY(idx) +
      (posAttr.getZ(idx) - centerP.z) * nrmAttr.getZ(idx);
  }
  if (outwardDot < 0) {
    const idxArr = geo.index.array;
    for (let k = 0; k < idxArr.length; k += 3) {
      const tmp = idxArr[k + 1];
      idxArr[k + 1] = idxArr[k + 2];
      idxArr[k + 2] = tmp;
    }
    geo.index.needsUpdate = true;
    geo.computeVertexNormals();
  }

  return ensureIndexedWithUV(geo);
}

function splitContiguousCaSegments(caList) {
  if (!caList || caList.length === 0) return [];
  const segs = [];
  let cur = [caList[0]];
  for (let i = 1; i < caList.length; i++) {
    const prev = caList[i - 1];
    const item = caList[i];
    const seqGap =
      prev.resSeq !== undefined && item.resSeq !== undefined
        ? Math.abs(item.resSeq - prev.resSeq) > 1
        : false;
    const spatialGap = prev.pos.distanceTo(item.pos) > 4.8;
    if (seqGap || spatialGap) {
      segs.push(cur);
      cur = [item];
    } else {
      cur.push(item);
    }
  }
  if (cur.length > 0) segs.push(cur);
  return segs;
}

function mergeRibbonSegments(geos) {
  const valid = geos.filter(Boolean);
  if (valid.length === 0) return null;
  if (valid.length === 1) return valid[0];
  const merged = mergeGeometries(valid, false);
  for (const g of valid) g.dispose();
  return merged;
}

/**
 * Smooth ChimeraX-style sculpted Ribbon/Cartoon mesh from CA trace + secondary structure,
 * automatically splitting at sequence/spatial gaps so hidden residues never leave bridge tubes.
 */
export function buildRibbonGeometry(caList, options = {}) {
  if (!caList || caList.length < 1) return null;
  const segments = splitContiguousCaSegments(caList);
  if (segments.length === 1 && caList.length < 4 && segments[0].length < 4) {
    // Allow isolated short fragments (e.g. after hiding flanking loops) to still render cleanly
    if (segments[0].length === 0) return null;
  }
  const built = segments.map((s) => buildSingleRibbonSegment(s, options));
  return mergeRibbonSegments(built);
}

/**
 * Splits a chain's CA trace across `residueOverrides.hidden` gaps and partitions
 * per-residue color overrides with midpoint boundary overlap for seamless junctions.
 *
 * @param {string} chainId
 * @param {Array<object>} caList
 * @param {object} [residueOverrides]
 * @param {{ quality?: string, smoothness?: number }} [cartoonOptions]
 * @returns {{ baseGeo: THREE.BufferGeometry | null, overrideGeos: Map<string, THREE.BufferGeometry> }}
 */
export function buildChainRibbonsWithOverrides(chainId, caList, residueOverrides = {}, cartoonOptions = {}) {
  const ro = normalizeResidueOverrides(residueOverrides);
  const hiddenSet = new Set(ro.hidden);
  const colorObj = ro.colors || {};
  const visibleCa = [];
  for (const item of caList || []) {
    const key = normalizeResidueKey(`${item.chain || chainId}:${item.resSeq}`);
    if (key && hiddenSet.has(key)) continue;
    visibleCa.push({ ...item, _resKey: key });
  }

  const baseSegGeos = [];
  const ovSegsByHex = new Map();
  const contiguousRuns = splitContiguousCaSegments(visibleCa);

  for (const run of contiguousRuns) {
    if (run.length === 0) continue;
    let start = 0;
    while (start < run.length) {
      const hex = (run[start]._resKey && colorObj[run[start]._resKey]) || null;
      let end = start;
      while (end + 1 < run.length) {
        const nextHex = (run[end + 1]._resKey && colorObj[run[end + 1]._resKey]) || null;
        if (nextHex !== hex) break;
        end += 1;
      }
      const slice = [];
      if (start > 0) {
        const prev = run[start - 1];
        const first = run[start];
        slice.push({
          ...first,
          pos: new THREE.Vector3().lerpVectors(prev.pos, first.pos, 0.5),
          oPos: first.oPos || prev.oPos || null,
        });
      }
      for (let i = start; i <= end; i++) slice.push(run[i]);
      if (end + 1 < run.length) {
        const last = run[end];
        const next = run[end + 1];
        slice.push({
          ...last,
          pos: new THREE.Vector3().lerpVectors(last.pos, next.pos, 0.5),
          oPos: last.oPos || next.oPos || null,
        });
      }
      const segGeo = buildSingleRibbonSegment(slice, cartoonOptions);
      if (segGeo) {
        if (hex) {
          if (!ovSegsByHex.has(hex)) ovSegsByHex.set(hex, []);
          ovSegsByHex.get(hex).push(segGeo);
        } else {
          baseSegGeos.push(segGeo);
        }
      }
      start = end + 1;
    }
  }

  const baseGeo = mergeRibbonSegments(baseSegGeos);
  const overrideGeos = new Map();
  for (const [hex, geos] of ovSegsByHex.entries()) {
    const merged = mergeRibbonSegments(geos);
    if (merged) overrideGeos.set(hex, merged);
  }
  return { baseGeo, overrideGeos };
}

function makeCylinderBetween(p1, p2, radius, radialSegs = 20, openEnded = false) {
  const dir = new THREE.Vector3().subVectors(p2, p1);
  const len = dir.length();
  if (len < 1e-4) return null;
  const geo = new THREE.CylinderGeometry(radius, radius, len, radialSegs, 1, openEnded);
  const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
  const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  const mat = new THREE.Matrix4().compose(mid, quat, new THREE.Vector3(1, 1, 1));
  geo.applyMatrix4(mat);
  return ensureIndexedWithUV(geo);
}

function makeSphereAt(pos, radius, wSeg = 28, hSeg = 20) {
  const geo = new THREE.SphereGeometry(radius, wSeg, hSeg);
  geo.translate(pos.x, pos.y, pos.z);
  return ensureIndexedWithUV(geo);
}

export function buildBallAndStickByElement(
  atoms,
  {
    atomScale = 0.34,
    bondRadius = 0.165,
    sameResidueOnly = false,
    fixedAtomRadius = null,
    includeBonds = true,
    sphereSegments = [28, 20],
    colorOverrideMap = null,
  } = {}
) {
  const buckets = new Map();
  const pushGeo = (key, geo) => {
    if (!geo) return;
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(geo);
  };
  const overrideColors =
    colorOverrideMap instanceof Map
      ? colorOverrideMap
      : colorOverrideMap && typeof colorOverrideMap === 'object'
        ? new Map(Object.entries(colorOverrideMap))
        : null;
  const bucketForAtom = (atom) => {
    if (overrideColors && overrideColors.size > 0 && atom.elem === 'C') {
      const k = normalizeResidueKey(`${atom.chain}:${atom.resSeq}`);
      const hex = k ? overrideColors.get(k) : null;
      if (typeof hex === 'string' && /^#[0-9a-fA-F]{6}$/.test(hex)) {
        return `C_OVR_${hex.slice(1).toLowerCase()}`;
      }
    }
    return atom.elem;
  };

  const [wSeg, hSeg] = sphereSegments;
  for (const a of atoms) {
    const r =
      fixedAtomRadius !== null && Number.isFinite(fixedAtomRadius)
        ? fixedAtomRadius
        : Math.max(0.16, (VDW_RADII[a.elem] || 1.7) * atomScale);
    pushGeo(bucketForAtom(a), makeSphereAt(a, r, wSeg, hSeg));
  }

  if (includeBonds) {
    for (let i = 0; i < atoms.length; i++) {
      const a = atoms[i];
      const ra = COV_RADII[a.elem] || 0.76;
      for (let j = i + 1; j < atoms.length; j++) {
        const b = atoms[j];
        if (sameResidueOnly && (a.chain !== b.chain || a.resSeq !== b.resSeq)) continue;
        const dist = Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
        const maxBond = ra + (COV_RADII[b.elem] || 0.76) + 0.44;
        if (dist > 0.6 && dist <= maxBond) {
          const pa = new THREE.Vector3(a.x, a.y, a.z);
          const pb = new THREE.Vector3(b.x, b.y, b.z);
          const mid = new THREE.Vector3().addVectors(pa, pb).multiplyScalar(0.5);
          pushGeo(bucketForAtom(a), makeCylinderBetween(pa, mid, bondRadius, 20, true));
          pushGeo(bucketForAtom(b), makeCylinderBetween(mid, pb, bondRadius, 20, true));
        }
      }
    }
  }

  const merged = new Map();
  for (const [elem, geos] of buckets) {
    if (geos.length > 0) {
      merged.set(elem, mergeGeometries(geos, false));
      for (const g of geos) g.dispose();
    }
  }
  return merged;
}

/**
 * Builds element-keyed Three.js ligand geometry across all 5 representation styles
 * (`sticks`, `ball-and-stick`, `spacefill`, `surface`, `wire`) or slim beadless sticks
 * for crystal-reference overlays (`isCrystalRef: true`).
 *
 * @param {Array<object>} atoms
 * @param {{ style?: string, isCrystalRef?: boolean }} [options]
 */
export function buildLigandGeometryByElement(
  atoms,
  { style = 'ball-and-stick', isCrystalRef = false } = {}
) {
  const normStyle = String(style || 'ball-and-stick').trim().toLowerCase();
  if (normStyle === 'spacefill') {
    return buildBallAndStickByElement(atoms, {
      atomScale: 1.0,
      sameResidueOnly: false,
      includeBonds: false,
      sphereSegments: [32, 24],
    });
  }
  if (normStyle === 'wire') {
    const r = isCrystalRef ? 0.05 : 0.066;
    return buildBallAndStickByElement(atoms, {
      fixedAtomRadius: r,
      bondRadius: r,
      sameResidueOnly: false,
      includeBonds: true,
      sphereSegments: [16, 10],
    });
  }
  if (normStyle === 'sticks' && isCrystalRef) {
    return buildBallAndStickByElement(atoms, {
      fixedAtomRadius: 0.105,
      bondRadius: 0.105,
      sameResidueOnly: false,
      includeBonds: true,
      sphereSegments: [18, 12],
    });
  }
  if (normStyle === 'full-sticks') {
    return buildBallAndStickByElement(atoms, {
      fixedAtomRadius: 0.155,
      bondRadius: 0.155,
      sameResidueOnly: false,
      includeBonds: true,
      sphereSegments: [24, 16],
    });
  }
  if (normStyle === 'sticks' || normStyle === 'surface') {
    return buildBallAndStickByElement(atoms, {
      fixedAtomRadius: 0.165,
      bondRadius: 0.165,
      sameResidueOnly: false,
      includeBonds: true,
      sphereSegments: [24, 16],
    });
  }
  return buildBallAndStickByElement(atoms, {
    atomScale: 0.35,
    bondRadius: 0.168,
    sameResidueOnly: false,
    includeBonds: true,
    sphereSegments: [28, 20],
  });
}

export function extractPocketAndHBonds(
  proteinAtoms,
  ligandAtoms,
  pocketRadius = 5.0,
  {
    includePocketAtoms = true,
    maxPocketResidues = Infinity,
    pocketResidueKeys = null,
    hbondCutoff = 3.5,
    maxHbonds = 16,
  } = {}
) {
  const contactKeys = includePocketAtoms ? new Set() : null;
  const hbondPairs = [];

  for (const pa of proteinAtoms) {
    let minD = Infinity;
    for (const la of ligandAtoms) {
      const d = Math.hypot(pa.x - la.x, pa.y - la.y, pa.z - la.z);
      if (d < minD) minD = d;
      if (
        d >= 2.2 &&
        d <= hbondCutoff &&
        (pa.elem === 'N' || pa.elem === 'O') &&
        (la.elem === 'N' || la.elem === 'O')
      ) {
        hbondPairs.push({
          p1: new THREE.Vector3(pa.x, pa.y, pa.z),
          p2: new THREE.Vector3(la.x, la.y, la.z),
          dist: d,
        });
      }
    }
    if (includePocketAtoms && minD <= pocketRadius) {
      contactKeys.add(`${pa.chain}:${pa.resSeq}`);
    }
  }

  hbondPairs.sort((a, b) => a.dist - b.dist);
  const topHBonds = hbondPairs.slice(0, maxHbonds);

  const dashGeos = [];
  for (const hb of topHBonds) {
    const dir = new THREE.Vector3().subVectors(hb.p2, hb.p1);
    const len = dir.length();
    const nDashes = Math.max(4, Math.floor(len / 0.45));
    for (let k = 0; k < nDashes; k++) {
      const t0 = (k + 0.15) / nDashes;
      const t1 = (k + 0.65) / nDashes;
      const q0 = new THREE.Vector3().lerpVectors(hb.p1, hb.p2, t0);
      const q1 = new THREE.Vector3().lerpVectors(hb.p1, hb.p2, t1);
      const g = makeCylinderBetween(q0, q1, 0.086, 16, false);
      if (g) dashGeos.push(g);
    }
  }
  const hbondGeometry = dashGeos.length ? mergeGeometries(dashGeos, false) : null;
  for (const g of dashGeos) g.dispose();

  let pocketAtoms = [];
  let pocketResidueCount = 0;
  if (includePocketAtoms && (contactKeys || pocketResidueKeys instanceof Set)) {
    let selectedKeys;
    if (pocketResidueKeys instanceof Set) {
      selectedKeys = pocketResidueKeys;
    } else {
      const resMinDist = new Map();
      for (const pa of proteinAtoms) {
        const key = `${pa.chain}:${pa.resSeq}`;
        if (!contactKeys.has(key)) continue;
        for (const la of ligandAtoms) {
          const d = Math.hypot(pa.x - la.x, pa.y - la.y, pa.z - la.z);
          if (!resMinDist.has(key) || d < resMinDist.get(key)) resMinDist.set(key, d);
        }
      }
      const sorted = [...resMinDist.entries()].sort((a, b) => a[1] - b[1]);
      const capped = Number.isFinite(maxPocketResidues) ? sorted.slice(0, maxPocketResidues) : sorted;
      selectedKeys = new Set(capped.map((e) => e[0]));
    }
    pocketResidueCount = selectedKeys.size;
    pocketAtoms = proteinAtoms.filter((a) => {
      const rawKey = `${a.chain}:${a.resSeq}`;
      const normKey = normalizeResidueKey(rawKey);
      return selectedKeys.has(rawKey) || (normKey ? selectedKeys.has(normKey) : false);
    });
  }

  return { pocketAtoms, hbondGeometry, hbondCount: topHBonds.length, pocketResidueCount };
}

/**
 * Resolves Studio-space clipping planes and optional inverted-slab / sphere specs
 * from canonical `viewOptics` + camera snapshot (`position`, `target`).
 * Planes follow Three.js `Plane.distanceToPoint(p) = normal.dot(p) + constant >= 0` (kept).
 *
 * @param {object} viewOptics
 * @param {{ position?: number[], target?: number[] }} [cameraSnapshot]
 * @param {{ includeSlab?: boolean, includeSlice?: boolean, sliceCenter?: number[] }} [options]
 */
export function buildStudioClipPlanes(
  viewOptics,
  cameraSnapshot = null,
  { includeSlab = true, includeSlice = true, sliceCenter = [0, 0, 0] } = {}
) {
  const vo = normalizeViewOptics(viewOptics);
  const posArr = cameraSnapshot?.position || [0, 0, 42];
  const tgtArr = cameraSnapshot?.target || [0, 0, 0];
  const camPos = new THREE.Vector3(Number(posArr[0] || 0), Number(posArr[1] || 0), Number(posArr[2] || 42));
  const camTgt = new THREE.Vector3(Number(tgtArr[0] || 0), Number(tgtArr[1] || 0), Number(tgtArr[2] || 0));
  const fwd = new THREE.Vector3().subVectors(camTgt, camPos);
  const camDist = fwd.length() || 42;
  fwd.divideScalar(camDist);

  const planes = [];
  let invertedSlab = null;
  let sphere = null;

  if (includeSlab && vo.slabEnabled) {
    const nearOff = Math.min(vo.slabNearOffset, vo.slabFarOffset - 0.5);
    const farOff = Math.max(vo.slabFarOffset, nearOff + 0.5);
    const nearDist = Math.max(0.2, camDist + nearOff);
    const farDist = Math.max(nearDist + 0.5, camDist + farOff);
    const pNear = camPos.clone().addScaledVector(fwd, nearDist);
    const pFar = camPos.clone().addScaledVector(fwd, farDist);
    planes.push(new THREE.Plane().setFromNormalAndCoplanarPoint(fwd, pNear));
    planes.push(new THREE.Plane().setFromNormalAndCoplanarPoint(fwd.clone().negate(), pFar));
  }

  if (includeSlice && vo.sliceMode !== 'none') {
    const center = new THREE.Vector3(
      Number(sliceCenter?.[0] || 0),
      Number(sliceCenter?.[1] || 0),
      Number(sliceCenter?.[2] || 0)
    );
    let n = fwd.clone().negate();
    if (vo.sliceMode === 'plane-x') n.set(1, 0, 0);
    else if (vo.sliceMode === 'plane-y') n.set(0, 1, 0);
    else if (vo.sliceMode === 'plane-z') n.set(0, 0, 1);

    const p0 = center.clone().addScaledVector(n, vo.sliceOffset);

    if (vo.sliceMode === 'pocket-sphere') {
      sphere = {
        center: [p0.x, p0.y, p0.z],
        radius: Math.max(2.0, Number(vo.sliceThickness || 12)),
        invert: Boolean(vo.sliceInvert),
      };
    } else if (vo.sliceMode === 'view-slab') {
      const halfT = 0.5 * Math.max(1.0, Number(vo.sliceThickness || 12));
      const pFront = p0.clone().addScaledVector(n, halfT);
      const pBack = p0.clone().addScaledVector(n, -halfT);
      if (!vo.sliceInvert) {
        planes.push(new THREE.Plane().setFromNormalAndCoplanarPoint(n.clone().negate(), pFront));
        planes.push(new THREE.Plane().setFromNormalAndCoplanarPoint(n.clone(), pBack));
      } else {
        invertedSlab = {
          negPlane: new THREE.Plane().setFromNormalAndCoplanarPoint(n.clone().negate(), pBack),
          posPlane: new THREE.Plane().setFromNormalAndCoplanarPoint(n.clone(), pFront),
        };
      }
    } else {
      const keepNormal = vo.sliceInvert ? n.clone() : n.clone().negate();
      planes.push(new THREE.Plane().setFromNormalAndCoplanarPoint(keepNormal, p0));
    }
  }

  return {
    planes,
    invertedSlab,
    sphere,
    isActive: planes.length > 0 || Boolean(invertedSlab) || Boolean(sphere),
  };
}

function clipPolyAgainstPlane(poly, plane) {
  if (!poly || poly.length < 3) return [];
  const out = [];
  const n = plane.normal;
  const c = plane.constant;

  const evalDist = (v) => n.x * v.px + n.y * v.py + n.z * v.pz + c;

  for (let i = 0; i < poly.length; i++) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    const da = evalDist(a);
    const db = evalDist(b);
    const aIn = da >= -1e-5;
    const bIn = db >= -1e-5;

    if (aIn && bIn) {
      out.push(b);
    } else if (aIn && !bIn) {
      const denom = da - db;
      const t = Math.abs(denom) > 1e-8 ? Math.max(0, Math.min(1, da / denom)) : 0.5;
      out.push(lerpClipVertex(a, b, t));
    } else if (!aIn && bIn) {
      const denom = da - db;
      const t = Math.abs(denom) > 1e-8 ? Math.max(0, Math.min(1, da / denom)) : 0.5;
      out.push(lerpClipVertex(a, b, t));
      out.push(b);
    }
  }
  return out;
}

function lerpClipVertex(a, b, t) {
  const s = 1 - t;
  const nx = a.nx * s + b.nx * t;
  const ny = a.ny * s + b.ny * t;
  const nz = a.nz * s + b.nz * t;
  const nLen = Math.hypot(nx, ny, nz) || 1;
  return {
    px: a.px * s + b.px * t,
    py: a.py * s + b.py * t,
    pz: a.pz * s + b.pz * t,
    nx: nx / nLen,
    ny: ny / nLen,
    nz: nz / nLen,
    u: a.u * s + b.u * t,
    v: a.v * s + b.v * t,
    r: a.r * s + b.r * t,
    g: a.g * s + b.g * t,
    b: a.b * s + b.b * t,
  };
}

/**
 * Clips a `THREE.BufferGeometry` against `clipSpec` (`{ planes, invertedSlab, sphere }`)
 * using triangle-level Sutherland-Hodgman clipping so WebGPU BVH renders respect slab and slice cuts.
 *
 * @param {THREE.BufferGeometry} geometry
 * @param {object} clipSpec
 * @returns {THREE.BufferGeometry}
 */
export function clipBufferGeometryToSlab(geometry, clipSpec) {
  if (!geometry?.attributes?.position) return geometry;
  const planes = Array.isArray(clipSpec)
    ? clipSpec
    : (clipSpec?.planes || []);
  const invertedSlab = Array.isArray(clipSpec) ? null : clipSpec?.invertedSlab || null;
  const sphere = Array.isArray(clipSpec) ? null : clipSpec?.sphere || null;
  if (planes.length === 0 && !invertedSlab && !sphere) {
    return geometry.clone();
  }

  const posAttr = geometry.attributes.position;
  const normAttr = geometry.attributes.normal;
  const uvAttr = geometry.attributes.uv;
  const colAttr = geometry.attributes.color;
  const indexAttr = geometry.index;
  const triCount = indexAttr ? Math.floor(indexAttr.count / 3) : Math.floor(posAttr.count / 3);

  const readVert = (idx) => ({
    px: posAttr.getX(idx),
    py: posAttr.getY(idx),
    pz: posAttr.getZ(idx),
    nx: normAttr ? normAttr.getX(idx) : 0,
    ny: normAttr ? normAttr.getY(idx) : 1,
    nz: normAttr ? normAttr.getZ(idx) : 0,
    u: uvAttr ? uvAttr.getX(idx) : 0,
    v: uvAttr ? uvAttr.getY(idx) : 0,
    r: colAttr ? colAttr.getX(idx) : 1,
    g: colAttr ? colAttr.getY(idx) : 1,
    b: colAttr ? colAttr.getZ(idx) : 1,
  });

  const outPos = [];
  const outNorm = [];
  const outUv = [];
  const outCol = [];
  const outIdx = [];

  const pushTri = (v0, v1, v2) => {
    if (sphere) {
      const cx = (v0.px + v1.px + v2.px) / 3 - sphere.center[0];
      const cy = (v0.py + v1.py + v2.py) / 3 - sphere.center[1];
      const cz = (v0.pz + v1.pz + v2.pz) / 3 - sphere.center[2];
      const d = Math.hypot(cx, cy, cz);
      const keep = sphere.invert ? d <= sphere.radius : d >= sphere.radius;
      if (!keep) return;
    }
    const base = outPos.length / 3;
    for (const v of [v0, v1, v2]) {
      outPos.push(v.px, v.py, v.pz);
      outNorm.push(v.nx, v.ny, v.nz);
      if (uvAttr) outUv.push(v.u, v.v);
      if (colAttr) outCol.push(v.r, v.g, v.b);
    }
    outIdx.push(base, base + 1, base + 2);
  };

  for (let t = 0; t < triCount; t++) {
    const i0 = indexAttr ? indexAttr.getX(t * 3) : t * 3;
    const i1 = indexAttr ? indexAttr.getX(t * 3 + 1) : t * 3 + 1;
    const i2 = indexAttr ? indexAttr.getX(t * 3 + 2) : t * 3 + 2;

    let poly = [readVert(i0), readVert(i1), readVert(i2)];
    for (let p = 0; p < planes.length && poly.length >= 3; p++) {
      poly = clipPolyAgainstPlane(poly, planes[p]);
    }
    if (poly.length < 3) continue;

    if (invertedSlab) {
      const leftPoly = clipPolyAgainstPlane(poly, invertedSlab.negPlane);
      for (let k = 1; k + 1 < leftPoly.length; k++) {
        pushTri(leftPoly[0], leftPoly[k], leftPoly[k + 1]);
      }
      const rightPoly = clipPolyAgainstPlane(poly, invertedSlab.posPlane);
      for (let k = 1; k + 1 < rightPoly.length; k++) {
        pushTri(rightPoly[0], rightPoly[k], rightPoly[k + 1]);
      }
    } else {
      for (let k = 1; k + 1 < poly.length; k++) {
        pushTri(poly[0], poly[k], poly[k + 1]);
      }
    }
  }

  const outGeo = new THREE.BufferGeometry();
  outGeo.setAttribute('position', new THREE.Float32BufferAttribute(outPos, 3));
  outGeo.setAttribute('normal', new THREE.Float32BufferAttribute(outNorm, 3));
  if (uvAttr) outGeo.setAttribute('uv', new THREE.Float32BufferAttribute(outUv, 2));
  if (colAttr) outGeo.setAttribute('color', new THREE.Float32BufferAttribute(outCol, 3));
  outGeo.setIndex(outIdx);
  if (outPos.length > 0) {
    outGeo.computeBoundingBox();
    outGeo.computeBoundingSphere();
  }
  return outGeo;
}
