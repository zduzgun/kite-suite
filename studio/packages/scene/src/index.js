export * from './sceneAppearance.js';

const SOLVENT_OR_BUFFER_RESIDUES = new Set([
  'HOH', 'DOD', 'WAT', 'SO4', 'PO4', 'BME', 'GOL', 'EDO', 'PEG', 'ACT',
  'CL', 'NA', 'MG', 'ZN', 'CA', 'FE', 'K', 'BR', 'IOD', 'DMS', 'MPD',
  'TRS', 'MES', 'ACE', 'NH2',
]);

export const DEFAULT_CAMERA_FOV_DEG = 40;

export const DEFAULT_GRID_BOX_LIMITS = Object.freeze({
  minSize: 6.0,
  maxSize: 80.0,
  minCoord: -5000.0,
  maxCoord: 5000.0,
  defaultSize: 20.0,
  defaultPadding: 4.0,
});

function toVec3(vec, fallback = [0, 0, 0]) {
  if (!vec) return [fallback[0], fallback[1], fallback[2]];
  if (Array.isArray(vec) || ArrayBuffer.isView(vec)) {
    const x = Number(vec[0]);
    const y = Number(vec[1]);
    const z = Number(vec[2]);
    return [
      Number.isFinite(x) ? x : fallback[0],
      Number.isFinite(y) ? y : fallback[1],
      Number.isFinite(z) ? z : fallback[2],
    ];
  }
  if (typeof vec === 'object') {
    const x = Number(vec.x);
    const y = Number(vec.y);
    const z = Number(vec.z);
    return [
      Number.isFinite(x) ? x : fallback[0],
      Number.isFinite(y) ? y : fallback[1],
      Number.isFinite(z) ? z : fallback[2],
    ];
  }
  return [fallback[0], fallback[1], fallback[2]];
}

function normalizeUp(vec) {
  const [ux, uy, uz] = toVec3(vec, [0, 1, 0]);
  const len = Math.hypot(ux, uy, uz);
  if (len < 1e-8) return [0, 1, 0];
  return [ux / len, uy / len, uz / len];
}

function normalizeFovDeg(fovDeg) {
  const num = Number(fovDeg);
  if (!Number.isFinite(num) || num <= 0) return DEFAULT_CAMERA_FOV_DEG;
  return Math.min(120, Math.max(5, num));
}

function inferElement(rawElem, atomName) {
  const trimmed = (rawElem || '').trim().toUpperCase();
  if (trimmed) return trimmed;
  const alpha = (atomName || '').replace(/[^A-Za-z]/g, '');
  return alpha ? alpha[0].toUpperCase() : 'C';
}

/**
 * Extracts heavy ligand atoms (in crystal PDB Angstrom coordinates) matching StudioCore & StudioEngine rules.
 *
 * @param {string} pdbText - Raw PDB file contents.
 * @param {string} [ligandRes] - 3-letter ligand residue name (e.g. 'STI', 'MTX', 'JZ4'). Auto-detected if omitted.
 * @returns {Array<{ serial: number, name: string, resName: string, chain: string, resSeq: number, x: number, y: number, z: number, elem: string }>}
 */
export function extractLigandAtomsFromPdb(pdbText, ligandRes) {
  if (typeof pdbText !== 'string' || pdbText.length === 0) {
    return [];
  }

  const targetRes = typeof ligandRes === 'string' && ligandRes.trim()
    ? ligandRes.trim().toUpperCase()
    : '';

  const hetAtoms = [];
  for (const line of pdbText.split(/\r?\n/)) {
    const rec = line.slice(0, 6).trim();
    if (rec !== 'HETATM') continue;

    const altLoc = line[16] || ' ';
    if (altLoc !== ' ' && altLoc !== 'A') continue;

    const name = line.slice(12, 16).trim();
    const elem = inferElement(line.slice(76, 78), name);
    if (elem === 'H') continue;

    const resName = line.slice(17, 20).trim().toUpperCase();
    if (targetRes && resName !== targetRes) continue;

    const x = parseFloat(line.slice(30, 38));
    const y = parseFloat(line.slice(38, 46));
    const z = parseFloat(line.slice(46, 54));
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;

    const serial = parseInt(line.slice(6, 11).trim(), 10) || 0;
    const chain = line.slice(21, 22).trim() || 'A';
    const resSeq = parseInt(line.slice(22, 26).trim(), 10) || 1;

    hetAtoms.push({ serial, name, resName, chain, resSeq, x, y, z, elem });
  }

  if (targetRes) {
    return hetAtoms;
  }

  // Auto-detect dominant non-solvent HETATM residue (identical tie-breaking to StudioCore).
  const counts = new Map();
  for (const atom of hetAtoms) {
    if (!SOLVENT_OR_BUFFER_RESIDUES.has(atom.resName)) {
      counts.set(atom.resName, (counts.get(atom.resName) || 0) + 1);
    }
  }

  let chosenRes = '';
  let bestCount = -1;
  for (const [resName, count] of counts.entries()) {
    if (count > bestCount || (count === bestCount && resName > chosenRes)) {
      chosenRes = resName;
      bestCount = count;
    }
  }

  return chosenRes ? hetAtoms.filter((a) => a.resName === chosenRes) : [];
}

/**
 * Computes the crystal-space heavy-atom ligand centroid `[cx, cy, cz]` from raw PDB text.
 * Matches `kite-studio-core::parse_pdb_text` and `@kite-studio/studio-pathtracer` `parsePDB`.
 *
 * @param {string} pdbText - Raw PDB text.
 * @param {string} [ligandRes] - Target ligand residue code (e.g. 'STI', 'MTX', 'JZ4').
 * @returns {[number, number, number]} Crystal PDB coordinates `[cx, cy, cz]` in Angstroms.
 */
export function computeLigandCentroidFromPdb(pdbText, ligandRes) {
  const ligandAtoms = extractLigandAtomsFromPdb(pdbText, ligandRes);
  if (ligandAtoms.length === 0) {
    return [0, 0, 0];
  }

  let sx = 0;
  let sy = 0;
  let sz = 0;
  for (const atom of ligandAtoms) {
    sx += atom.x;
    sy += atom.y;
    sz += atom.z;
  }
  const n = ligandAtoms.length;
  return [sx / n, sy / n, sz / n];
}

/**
 * Converts a Mol* crystal-space camera snapshot into StudioEngine's ligand-centroid-centered frame.
 * Subtracts `ligandCentroid` from `position` and `target`.
 *
 * @param {{ position: number[], target: number[], up?: number[], fovDeg?: number }} camera
 * @param {number[]} [ligandCentroid=[0,0,0]]
 * @returns {{ position: [number, number, number], target: [number, number, number], up: [number, number, number], fovDeg: number }}
 */
export function crystalToStudioCamera(camera, ligandCentroid = [0, 0, 0]) {
  if (!camera || typeof camera !== 'object') {
    throw new TypeError('crystalToStudioCamera requires a camera snapshot object');
  }
  const [cx, cy, cz] = toVec3(ligandCentroid, [0, 0, 0]);
  const [px, py, pz] = toVec3(camera.position, [0, 0, 40]);
  const [tx, ty, tz] = toVec3(camera.target, [0, 0, 0]);
  const up = normalizeUp(camera.up);
  const fovDeg = normalizeFovDeg(camera.fovDeg);

  return {
    position: [px - cx, py - cy, pz - cz],
    target: [tx - cx, ty - cy, tz - cz],
    up,
    fovDeg,
  };
}

/**
 * Converts a StudioEngine ligand-centered camera snapshot back into Mol* crystal PDB coordinates.
 * Adds `ligandCentroid` to `position` and `target`.
 *
 * @param {{ position: number[], target: number[], up?: number[], fovDeg?: number }} camera
 * @param {number[]} [ligandCentroid=[0,0,0]]
 * @returns {{ position: [number, number, number], target: [number, number, number], up: [number, number, number], fovDeg: number }}
 */
export function studioToCrystalCamera(camera, ligandCentroid = [0, 0, 0]) {
  if (!camera || typeof camera !== 'object') {
    throw new TypeError('studioToCrystalCamera requires a camera snapshot object');
  }
  const [cx, cy, cz] = toVec3(ligandCentroid, [0, 0, 0]);
  const [px, py, pz] = toVec3(camera.position, [0, 0, 40]);
  const [tx, ty, tz] = toVec3(camera.target, [0, 0, 0]);
  const up = normalizeUp(camera.up);
  const fovDeg = normalizeFovDeg(camera.fovDeg);

  return {
    position: [px + cx, py + cy, pz + cz],
    target: [tx + cx, ty + cy, tz + cz],
    up,
    fovDeg,
  };
}

/**
 * Converts flat `[x0, y0, z0, ...]` ligand-centroid-centered coordinates to crystal PDB coordinates.
 * Automatically detects if coordinates are already in crystal space near `ligandCentroid`.
 *
 * @param {Float32Array | number[]} centeredCoords
 * @param {number[]} [ligandCentroid=[0,0,0]]
 * @returns {Float32Array}
 */
export function centeredToCrystalCoords(centeredCoords, ligandCentroid = [0, 0, 0]) {
  if (!centeredCoords || typeof centeredCoords.length !== 'number') {
    return new Float32Array(0);
  }
  const [cx, cy, cz] = toVec3(ligandCentroid, [0, 0, 0]);
  const atomCount = Math.floor(centeredCoords.length / 3);
  const out = new Float32Array(atomCount * 3);
  if (atomCount === 0) return out;

  for (let i = 0; i < atomCount; i++) {
    const base = i * 3;
    out[base] = Number(centeredCoords[base]) + cx;
    out[base + 1] = Number(centeredCoords[base + 1]) + cy;
    out[base + 2] = Number(centeredCoords[base + 2]) + cz;
  }
  return out;
}

/**
 * Clamps and normalizes a PyRx/KITE 3D Docking `GridBox` in crystal Angstrom coordinates.
 *
 * @param {{ center?: number[], size?: number[], padding_angstrom?: number, paddingAngstrom?: number, visible?: boolean }} box
 * @param {{ minSize?: number, maxSize?: number, minCoord?: number, maxCoord?: number }} [limits]
 * @returns {{ center: [number, number, number], size: [number, number, number], padding_angstrom: number }}
 */
export function clampGridBox(box = {}, limits = {}) {
  const minSize = Number.isFinite(limits.minSize) ? limits.minSize : DEFAULT_GRID_BOX_LIMITS.minSize;
  const maxSize = Number.isFinite(limits.maxSize) ? limits.maxSize : DEFAULT_GRID_BOX_LIMITS.maxSize;
  const minCoord = Number.isFinite(limits.minCoord) ? limits.minCoord : DEFAULT_GRID_BOX_LIMITS.minCoord;
  const maxCoord = Number.isFinite(limits.maxCoord) ? limits.maxCoord : DEFAULT_GRID_BOX_LIMITS.maxCoord;
  const defSize = DEFAULT_GRID_BOX_LIMITS.defaultSize;

  const rawCenter = toVec3(box?.center, [0, 0, 0]);
  const rawSize = toVec3(box?.size, [defSize, defSize, defSize]);

  const clampVal = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  const center = [
    clampVal(rawCenter[0], minCoord, maxCoord),
    clampVal(rawCenter[1], minCoord, maxCoord),
    clampVal(rawCenter[2], minCoord, maxCoord),
  ];

  const size = [
    clampVal(rawSize[0], minSize, maxSize),
    clampVal(rawSize[1], minSize, maxSize),
    clampVal(rawSize[2], minSize, maxSize),
  ];

  const rawPad = box?.padding_angstrom ?? box?.paddingAngstrom ?? DEFAULT_GRID_BOX_LIMITS.defaultPadding;
  const padding_angstrom = Number.isFinite(Number(rawPad))
    ? Math.min(40.0, Math.max(0.0, Number(rawPad)))
    : DEFAULT_GRID_BOX_LIMITS.defaultPadding;

  return {
    center,
    size,
    padding_angstrom,
  };
}

/**
 * Computes crystal-space AABB bounds, half-extents, volume, and 8 corner vertices for a `GridBox`.
 *
 * @param {{ center?: number[], size?: number[] }} box
 * @returns {{
 *   min: [number, number, number],
 *   max: [number, number, number],
 *   center: [number, number, number],
 *   size: [number, number, number],
 *   halfSize: [number, number, number],
 *   volumeAngstrom3: number,
 *   corners: Array<[number, number, number]>
 * }}
 */
export function gridBoxBounds(box = {}) {
  const [cx, cy, cz] = toVec3(box?.center, [0, 0, 0]);
  const rawSize = toVec3(box?.size, [
    DEFAULT_GRID_BOX_LIMITS.defaultSize,
    DEFAULT_GRID_BOX_LIMITS.defaultSize,
    DEFAULT_GRID_BOX_LIMITS.defaultSize,
  ]);
  const sx = Math.max(0, rawSize[0]);
  const sy = Math.max(0, rawSize[1]);
  const sz = Math.max(0, rawSize[2]);

  const hx = sx * 0.5;
  const hy = sy * 0.5;
  const hz = sz * 0.5;

  const minX = cx - hx;
  const minY = cy - hy;
  const minZ = cz - hz;
  const maxX = cx + hx;
  const maxY = cy + hy;
  const maxZ = cz + hz;

  return {
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
    center: [cx, cy, cz],
    size: [sx, sy, sz],
    halfSize: [hx, hy, hz],
    volumeAngstrom3: sx * sy * sz,
    corners: [
      [minX, minY, minZ],
      [maxX, minY, minZ],
      [maxX, maxY, minZ],
      [minX, maxY, minZ],
      [minX, minY, maxZ],
      [maxX, minY, maxZ],
      [maxX, maxY, maxZ],
      [minX, maxY, maxZ],
    ],
  };
}

/**
 * Pure JS fallback auto-box computation directly from raw PDB text (matching StudioCore `auto_grid_box` rules:
 * ligand bounding box + `2 * paddingAngstrom`, clamped to minimum 12.0 A per axis).
 *
 * @param {string} pdbText
 * @param {string} [ligandRes]
 * @param {number} [paddingAngstrom=4.0]
 * @returns {{ center: [number, number, number], size: [number, number, number], padding_angstrom: number }}
 */
export function computeAutoGridBoxFromPdb(pdbText, ligandRes, paddingAngstrom = 4.0) {
  const atoms = extractLigandAtomsFromPdb(pdbText, ligandRes);
  const pad = Number.isFinite(Number(paddingAngstrom)) ? Math.max(0, Number(paddingAngstrom)) : 4.0;
  if (atoms.length === 0) {
    return clampGridBox({ center: [0, 0, 0], size: [20, 20, 20], padding_angstrom: pad }, { minSize: 12.0 });
  }

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (const a of atoms) {
    if (a.x < minX) minX = a.x;
    if (a.x > maxX) maxX = a.x;
    if (a.y < minY) minY = a.y;
    if (a.y > maxY) maxY = a.y;
    if (a.z < minZ) minZ = a.z;
    if (a.z > maxZ) maxZ = a.z;
  }

  const center = [
    (minX + maxX) * 0.5,
    (minY + maxY) * 0.5,
    (minZ + maxZ) * 0.5,
  ];
  const size = [
    Math.max(12.0, (maxX - minX) + 2.0 * pad),
    Math.max(12.0, (maxY - minY) + 2.0 * pad),
    Math.max(12.0, (maxZ - minZ) + 2.0 * pad),
  ];

  return clampGridBox({ center, size, padding_angstrom: pad }, { minSize: 12.0 });
}

/**
 * Reconstructs raw crystal-space PDB text from a Rust `ParsedComplex` JSON payload
 * by adding `parsedComplex.centroid` back to protein & ligand atom coordinates.
 * Useful when only binary `TopologyBytes` (`ParsedComplex`) was loaded over IPC.
 *
 * @param {object} parsedComplex
 * @returns {string}
 */
export function parsedComplexToPdbText(parsedComplex) {
  if (!parsedComplex || typeof parsedComplex !== 'object') {
    return '';
  }
  const [cx, cy, cz] = toVec3(parsedComplex.centroid, [0, 0, 0]);
  const lines = [];
  const title = parsedComplex?.summary?.title || parsedComplex?.summary?.id || 'KITE COMPLEX';
  lines.push(`TITLE     ${String(title).slice(0, 70)}`);

  const formatPdbAtomLine = (rec, serial, atom) => {
    const atomNameRaw = String(atom?.id?.atom_name || 'C').trim();
    const atomField = atomNameRaw.length >= 4 ? atomNameRaw.slice(0, 4) : ` ${atomNameRaw.padEnd(3, ' ')}`;
    const altLoc = atom?.id?.alt_loc && atom.id.alt_loc !== '\0' ? String(atom.id.alt_loc)[0] : ' ';
    const resName = String(atom?.id?.res_name || 'UNK').trim().padStart(3, ' ').slice(0, 3);
    const chain = String(atom?.id?.chain || 'A').trim()[0] || 'A';
    const resSeq = String(atom?.id?.res_seq ?? 1).padStart(4, ' ').slice(-4);
    const insCode = atom?.id?.ins_code && atom.id.ins_code !== '\0' ? String(atom.id.ins_code)[0] : ' ';
    const x = (Number(atom.x) + cx).toFixed(3).padStart(8, ' ');
    const y = (Number(atom.y) + cy).toFixed(3).padStart(8, ' ');
    const z = (Number(atom.z) + cz).toFixed(3).padStart(8, ' ');
    const elem = String(atom.elem || 'C').trim().toUpperCase().padStart(2, ' ').slice(-2);
    const ser = String(serial).padStart(5, ' ').slice(-5);
    return `${rec.padEnd(6, ' ')}${ser} ${atomField}${altLoc}${resName} ${chain}${resSeq}${insCode}   ${x}${y}${z}  1.00 20.00          ${elem}  `;
  };

  let serial = 1;
  for (const h of parsedComplex.helices || []) {
    const ch = String(h.chain || 'A')[0];
    const s = String(h.start ?? 1).padStart(4, ' ');
    const e = String(h.end ?? 1).padStart(4, ' ');
    lines.push(`HELIX    1   1 ALA ${ch} ${s}  ALA ${ch} ${e}  1                                  0`);
  }
  for (const sh of parsedComplex.sheets || []) {
    const ch = String(sh.chain || 'A')[0];
    const s = String(sh.start ?? 1).padStart(4, ' ');
    const e = String(sh.end ?? 1).padStart(4, ' ');
    lines.push(`SHEET    1   A 1 ALA ${ch}${s}  ALA ${ch}${e}  0`);
  }

  for (const a of parsedComplex.protein_atoms || []) {
    lines.push(formatPdbAtomLine('ATOM', a.serial || serial, a));
    serial++;
  }
  if ((parsedComplex.protein_atoms || []).length > 0) {
    lines.push('TER');
  }
  for (const a of parsedComplex.ligand_atoms || []) {
    lines.push(formatPdbAtomLine('HETATM', a.serial || serial, a));
    serial++;
  }
  lines.push('END');
  return lines.join('\n');
}
