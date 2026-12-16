export const RESIDUE_LABEL_FORMATS = Object.freeze([
  { id: 'title3_num', label: 'Asp18 (Default)', example: 'Asp18' },
  { id: 'upper3_num', label: 'ASP18', example: 'ASP18' },
  { id: 'code1_num', label: 'D18', example: 'D18' },
  { id: 'chain_title3_num', label: 'A:Asp18', example: 'A:Asp18' },
  { id: 'title3_num_chain', label: 'Asp18 (A)', example: 'Asp18 (A)' },
  { id: 'title3_space_num', label: 'Asp 18', example: 'Asp 18' },
  { id: 'custom', label: 'Custom...', example: '{Res}{num}' },
]);

export const RESIDUE_LABEL_SCOPES = Object.freeze([
  'off',
  'interacting',
  'pocket',
  'pinned',
  'all',
]);

export const RESIDUE_LABEL_STYLES = Object.freeze(['halo', 'pill']);

export const RESIDUE_HIGHLIGHT_PALETTE = Object.freeze([
  { id: 'coral', label: 'Coral Red', hex: '#ef4444' },
  { id: 'amber', label: 'Amber Gold', hex: '#f59e0b' },
  { id: 'emerald', label: 'Emerald', hex: '#10b981' },
  { id: 'sky', label: 'Sky Cyan', hex: '#0ea5e9' },
  { id: 'violet', label: 'Violet', hex: '#8b5cf6' },
  { id: 'magenta', label: 'Magenta', hex: '#ec4899' },
]);

/**
 * Parses a canonical residue key (`"A:25"`, `"A:25A"`, `"A:25_A"`, `"A:ASP25"`, or `"ASP A:25"`).
 * Returns `{ chain, resSeq, insCode }` or `null` when invalid.
 */
export function parseResidueKey(rawKey) {
  if (rawKey && typeof rawKey === 'object') {
    const ch = String(rawKey.chain ?? '').trim().toUpperCase();
    const seq = Number(rawKey.resSeq ?? rawKey.res_seq);
    const ins = String(rawKey.insCode ?? rawKey.ins_code ?? '').trim().toUpperCase();
    if (!ch || !Number.isInteger(seq)) return null;
    return { chain: ch, resSeq: seq, insCode: ins === '\0' ? '' : ins.slice(0, 1) };
  }
  const cleaned = String(rawKey ?? '').trim().replace(/:+$/, '');
  const m =
    /^([A-Za-z0-9_.-]+):(-?\d+)(?:_?([A-Za-z]))?$/.exec(cleaned) ||
    /^[A-Za-z0-9]{1,4}\s+([A-Za-z0-9_.-]+):(-?\d+)(?:_?([A-Za-z]))?$/.exec(cleaned) ||
    /^([A-Za-z0-9_.-]+):[A-Za-z]{1,4}\s*(-?\d+)(?:_?([A-Za-z]))?$/.exec(cleaned);
  if (!m) return null;
  const resSeq = Number(m[2]);
  if (!Number.isInteger(resSeq)) return null;
  return {
    chain: m[1].toUpperCase(),
    resSeq,
    insCode: (m[3] || '').toUpperCase(),
  };
}

/**
 * Normalizes a residue identifier to `"CHAIN:RESSEQ"` (or `"CHAIN:RESSEQ_INSCODE"`), or `null` if invalid.
 */
export function normalizeResidueKey(rawKey) {
  const parsed = parseResidueKey(rawKey);
  if (!parsed) return null;
  return parsed.insCode
    ? `${parsed.chain}:${parsed.resSeq}_${parsed.insCode}`
    : `${parsed.chain}:${parsed.resSeq}`;
}

export function createDefaultResidueOverrides() {
  return {
    hidden: [],
    sticks: [],
    hiddenSticks: [],
    colors: {},
  };
}

function compareResidueKeys(a, b) {
  const pa = parseResidueKey(a);
  const pb = parseResidueKey(b);
  if (pa && pb) {
    if (pa.chain !== pb.chain) return pa.chain.localeCompare(pb.chain);
    if (pa.resSeq !== pb.resSeq) return pa.resSeq - pb.resSeq;
    return pa.insCode.localeCompare(pb.insCode);
  }
  return a.localeCompare(b);
}

/**
 * Normalizes per-residue override state `{ hidden, sticks, hiddenSticks, colors }`.
 * Invariant: any key present in `sticks` is removed from `hiddenSticks`.
 */
export function normalizeResidueOverrides(raw = {}) {
  const src = raw && typeof raw === 'object' ? raw : {};
  const toUniqueSorted = (arr) => {
    if (!Array.isArray(arr)) return [];
    const set = new Set();
    for (const item of arr) {
      const norm = normalizeResidueKey(item);
      if (norm) set.add(norm);
    }
    return [...set].sort(compareResidueKeys);
  };

  const hidden = toUniqueSorted(src.hidden);
  const sticks = toUniqueSorted(src.sticks);
  const sticksSet = new Set(sticks);
  const hiddenSticks = toUniqueSorted(src.hiddenSticks ?? src.hidden_sticks).filter(
    (k) => !sticksSet.has(k)
  );

  const colors = {};
  const rawColors = src.colors && typeof src.colors === 'object' ? src.colors : {};
  const colorEntries = [];
  for (const [k, v] of Object.entries(rawColors)) {
    const norm = normalizeResidueKey(k);
    if (!norm || v === undefined || v === null) continue;
    const hex = normalizeHexColor(v, '');
    if (/^#[0-9a-f]{6}$/.test(hex)) {
      colorEntries.push([norm, hex]);
    }
  }
  colorEntries.sort(([a], [b]) => compareResidueKeys(a, b));
  for (const [k, v] of colorEntries) {
    colors[k] = v;
  }

  return {
    hidden,
    sticks,
    hiddenSticks,
    colors,
  };
}

export const CAMERA_PROJECTION_OPTIONS = Object.freeze([
  { id: 'perspective', label: 'Perspective' },
  { id: 'orthographic', label: 'Orthographic' },
]);

export const SLICE_MODE_OPTIONS = Object.freeze([
  { id: 'none', label: 'Off' },
  { id: 'view-plane', label: 'Camera Plane' },
  { id: 'view-slab', label: 'Camera Slab (2-Plane)' },
  { id: 'plane-x', label: 'X Plane' },
  { id: 'plane-y', label: 'Y Plane' },
  { id: 'plane-z', label: 'Z Plane' },
  { id: 'pocket-sphere', label: 'Pocket Sphere' },
]);

export function createDefaultViewOptics() {
  return {
    projection: 'perspective',
    fovDeg: 36,
    orthoScale: 42,
    slabEnabled: false,
    slabNearOffset: -28.0,
    slabFarOffset: 28.0,
    slabLockThickness: false,
    sliceMode: 'none',
    sliceOffset: 0.0,
    sliceThickness: 14.0,
    sliceInvert: false,
    sliceAffectAtoms: false,
    fogEnabled: false,
    fogFrontIntensity: 0.0,
    fogBackIntensity: 0.6,
    fogClearHalfWidth: 8.0,
    focusOffset: 0.0,
    dofEnabled: false,
    dofFStop: 2.8,
  };
}

function clampFinite(val, min, max, fallback) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function normalizeViewOptics(raw = {}) {
  const def = createDefaultViewOptics();
  const src = raw && typeof raw === 'object' ? raw : {};
  const rawProj = String(src.projection ?? def.projection).trim().toLowerCase();
  const projection = rawProj === 'orthographic' || rawProj === 'ortho' ? 'orthographic' : 'perspective';
  const fovDeg = Math.round(clampFinite(src.fovDeg ?? src.fov_deg, 10, 120, def.fovDeg) * 10) / 10;
  const orthoScale = Math.round(clampFinite(src.orthoScale ?? src.ortho_scale, 6, 240, def.orthoScale) * 10) / 10;

  const slabEnabled =
    src.slabEnabled !== undefined
      ? Boolean(src.slabEnabled)
      : src.slab_enabled !== undefined
        ? Boolean(src.slab_enabled)
        : def.slabEnabled;
  const slabNearOffset =
    Math.round(clampFinite(src.slabNearOffset ?? src.slab_near_offset, -180, 175, def.slabNearOffset) * 10) / 10;
  const rawFar = clampFinite(src.slabFarOffset ?? src.slab_far_offset, -175, 180, def.slabFarOffset);
  const slabFarOffset = Math.round(Math.max(slabNearOffset + 1.5, rawFar) * 10) / 10;
  const slabLockThickness =
    src.slabLockThickness !== undefined
      ? Boolean(src.slabLockThickness)
      : src.slab_lock_thickness !== undefined
        ? Boolean(src.slab_lock_thickness)
        : def.slabLockThickness;

  const rawSlice = String(src.sliceMode ?? src.slice_mode ?? def.sliceMode).trim().toLowerCase();
  const sliceMode = SLICE_MODE_OPTIONS.some((o) => o.id === rawSlice) ? rawSlice : def.sliceMode;
  const sliceOffset = Math.round(clampFinite(src.sliceOffset ?? src.slice_offset, -80, 80, def.sliceOffset) * 10) / 10;
  const sliceThickness =
    Math.round(clampFinite(src.sliceThickness ?? src.slice_thickness, 2, 120, def.sliceThickness) * 10) / 10;
  const sliceInvert =
    src.sliceInvert !== undefined
      ? Boolean(src.sliceInvert)
      : src.slice_invert !== undefined
        ? Boolean(src.slice_invert)
        : def.sliceInvert;
  const sliceAffectAtoms =
    src.sliceAffectAtoms !== undefined
      ? Boolean(src.sliceAffectAtoms)
      : src.slice_affect_atoms !== undefined
        ? Boolean(src.slice_affect_atoms)
        : def.sliceAffectAtoms;

  const fogEnabled =
    src.fogEnabled !== undefined
      ? Boolean(src.fogEnabled)
      : src.fog_enabled !== undefined
        ? Boolean(src.fog_enabled)
        : def.fogEnabled;
  const fogFrontIntensity =
    Math.round(clampFinite(src.fogFrontIntensity ?? src.fog_front_intensity, 0, 1, def.fogFrontIntensity) * 100) / 100;
  const fogBackIntensity =
    Math.round(clampFinite(src.fogBackIntensity ?? src.fog_back_intensity, 0, 1, def.fogBackIntensity) * 100) / 100;
  const fogClearHalfWidth =
    Math.round(clampFinite(src.fogClearHalfWidth ?? src.fog_clear_half_width, 1, 80, def.fogClearHalfWidth) * 10) / 10;
  const focusOffset = Math.round(clampFinite(src.focusOffset ?? src.focus_offset, -80, 80, def.focusOffset) * 10) / 10;

  const dofEnabled =
    src.dofEnabled !== undefined
      ? Boolean(src.dofEnabled)
      : src.dof_enabled !== undefined
        ? Boolean(src.dof_enabled)
        : def.dofEnabled;
  const dofFStop = Math.round(clampFinite(src.dofFStop ?? src.dof_fstop, 0.7, 32, def.dofFStop) * 10) / 10;

  return {
    projection,
    fovDeg,
    orthoScale,
    slabEnabled,
    slabNearOffset,
    slabFarOffset,
    slabLockThickness,
    sliceMode,
    sliceOffset,
    sliceThickness,
    sliceInvert,
    sliceAffectAtoms,
    fogEnabled,
    fogFrontIntensity,
    fogBackIntensity,
    fogClearHalfWidth,
    focusOffset,
    dofEnabled,
    dofFStop,
  };
}

/**
 * Evaluates smoothstep front + back depth-cueing fog factor in `[0, 1]`.
 * Regions inside `[focusDepth - clearHalfWidth, focusDepth + clearHalfWidth]` remain completely clear (`0`).
 */
export function evaluateFrontBackFogFactor(
  eyeDepth,
  {
    focusDepth = 50,
    clearHalfWidth = 8,
    nearDepth = 1,
    farDepth = 120,
    frontIntensity = 0,
    backIntensity = 0.6,
  } = {}
) {
  const z = Number(eyeDepth);
  if (!Number.isFinite(z)) return 0;
  const focus = Number.isFinite(Number(focusDepth)) ? Number(focusDepth) : 50;
  const half = Math.max(0.5, Number.isFinite(Number(clearHalfWidth)) ? Number(clearHalfWidth) : 8);
  const frontStart = focus - half;
  const backStart = focus + half;

  if (z >= frontStart && z <= backStart) {
    return 0;
  }
  if (z < frontStart) {
    const f = clampFinite(frontIntensity, 0, 1, 0);
    if (f <= 0) return 0;
    const nearD = Number.isFinite(Number(nearDepth)) ? Number(nearDepth) : frontStart - 20;
    const span = Math.max(0.5, frontStart - nearD);
    const t = Math.min(1, Math.max(0, (frontStart - z) / span));
    return f * t * t * (3 - 2 * t);
  }
  const b = clampFinite(backIntensity, 0, 1, 0);
  if (b <= 0) return 0;
  const farD = Number.isFinite(Number(farDepth)) ? Number(farDepth) : backStart + 20;
  const span = Math.max(0.5, farD - backStart);
  const t = Math.min(1, Math.max(0, (z - backStart) / span));
  return b * t * t * (3 - 2 * t);
}

export const DEFAULT_RESIDUE_LABEL_CONFIG = Object.freeze({
  scope: 'off',
  format: 'title3_num',
  customTemplate: '{Res}{num}',
  style: 'halo',
  fontSize: 12,
  color: '#16202e',
  showInStudio: true,
  pinnedKeys: [],
});

export const SCENE_COMPONENT_IDS = Object.freeze([
  'cartoon',
  'surface',
  'pocket',
  'ligand',
  'crystalLigand',
  'hbonds',
  'metals',
]);

export const SCENE_COMPONENT_META = Object.freeze({
  cartoon: { id: 'cartoon', label: 'Protein Cartoon', allowColorModes: ['chain', 'uniform'] },
  surface: { id: 'surface', label: 'Molecular Surface', allowColorModes: ['chain', 'uniform', 'sasa'] },
  pocket: { id: 'pocket', label: 'Pocket Residues', allowColorModes: ['cpk', 'uniform'] },
  ligand: { id: 'ligand', label: 'Ligand', allowColorModes: ['cpk', 'uniform'] },
  crystalLigand: { id: 'crystalLigand', label: 'Crystal Ligand', allowColorModes: ['cpk', 'uniform'] },
  hbonds: { id: 'hbonds', label: 'H-Bonds', allowColorModes: ['uniform'] },
  metals: { id: 'metals', label: 'Metals / Cofactors', allowColorModes: ['cpk', 'uniform'] },
});

export const MATERIAL_TEXTURE_DEFINITIONS = Object.freeze({
  'satin-studio': {
    id: 'satin-studio',
    label: 'Satin Studio',
    textureKind: null,
    defaults: {
      roughness: 0.34,
      metalness: 0.04,
      clearcoat: 0.22,
      clearcoatRoughness: 0.22,
      opacity: 1.0,
      textureScale: 1.5,
    },
    molstar: { roughness: 0.32, metalness: 0.04, bumpiness: 0.0 },
  },
  'glossy-enamel': {
    id: 'glossy-enamel',
    label: 'Glossy Enamel / Lacquer',
    textureKind: null,
    defaults: {
      roughness: 0.14,
      metalness: 0.06,
      clearcoat: 0.85,
      clearcoatRoughness: 0.06,
      opacity: 1.0,
      textureScale: 1.5,
    },
    molstar: { roughness: 0.16, metalness: 0.06, bumpiness: 0.0 },
  },
  'matte-clay': {
    id: 'matte-clay',
    label: 'Matte Clay',
    textureKind: 'grain',
    defaults: {
      roughness: 0.78,
      metalness: 0.0,
      clearcoat: 0.0,
      clearcoatRoughness: 0.4,
      opacity: 1.0,
      textureScale: 2.0,
    },
    molstar: { roughness: 0.85, metalness: 0.0, bumpiness: 0.35 },
  },
  porcelain: {
    id: 'porcelain',
    label: 'Glazed Porcelain',
    textureKind: null,
    defaults: {
      roughness: 0.2,
      metalness: 0.0,
      clearcoat: 0.72,
      clearcoatRoughness: 0.08,
      opacity: 1.0,
      textureScale: 1.5,
    },
    molstar: { roughness: 0.2, metalness: 0.0, bumpiness: 0.0 },
  },
  'brushed-metal': {
    id: 'brushed-metal',
    label: 'Brushed Metal',
    textureKind: 'brushed',
    defaults: {
      roughness: 0.3,
      metalness: 0.92,
      clearcoat: 0.18,
      clearcoatRoughness: 0.16,
      anisotropy: 0.65,
      opacity: 1.0,
      textureScale: 2.5,
    },
    molstar: { roughness: 0.32, metalness: 0.9, bumpiness: 0.28 },
  },
  'polished-metal': {
    id: 'polished-metal',
    label: 'Polished Metal',
    textureKind: null,
    defaults: {
      roughness: 0.12,
      metalness: 0.96,
      clearcoat: 0.45,
      clearcoatRoughness: 0.06,
      opacity: 1.0,
      textureScale: 1.5,
    },
    molstar: { roughness: 0.14, metalness: 0.95, bumpiness: 0.0 },
  },
  'frosted-glass': {
    id: 'frosted-glass',
    label: 'Frosted Crystal Glass',
    textureKind: null,
    defaults: {
      roughness: 0.14,
      metalness: 0.0,
      ior: 1.33,
      transmission: 0.96,
      thickness: 0.0,
      attenuationDistance: 12.0,
      fresnelFalloff: 0.72,
      specularIntensity: 1.28,
      dispersion: 0.0,
      clearcoat: 0.78,
      clearcoatRoughness: 0.05,
      opacity: 1.0,
      textureScale: 1.5,
    },
    molstar: { roughness: 0.16, metalness: 0.0, bumpiness: 0.0 },
  },
  'organic-sss': {
    id: 'organic-sss',
    label: 'Organic Waxy SSS',
    textureKind: null,
    defaults: {
      roughness: 0.28,
      metalness: 0.0,
      ior: 1.38,
      transmission: 1.0,
      thickness: 6.0,
      attenuationDistance: 2.0,
      scatterStrength: 0.88,
      scatterAnisotropy: 0.32,
      clearcoat: 0.34,
      clearcoatRoughness: 0.18,
      opacity: 1.0,
      textureScale: 1.5,
    },
    molstar: { roughness: 0.28, metalness: 0.0, bumpiness: 0.05 },
  },
  'velvet-matte': {
    id: 'velvet-matte',
    label: 'Soft Velvet',
    textureKind: 'weave',
    defaults: {
      roughness: 0.72,
      metalness: 0.0,
      sheen: 0.92,
      sheenRoughness: 0.45,
      clearcoat: 0.0,
      opacity: 1.0,
      textureScale: 3.0,
    },
    molstar: { roughness: 0.75, metalness: 0.0, bumpiness: 0.25 },
  },
  'micro-grain': {
    id: 'micro-grain',
    label: 'Micro-Grain Stone',
    textureKind: 'grain',
    defaults: {
      roughness: 0.62,
      metalness: 0.05,
      clearcoat: 0.08,
      clearcoatRoughness: 0.35,
      opacity: 1.0,
      textureScale: 3.5,
    },
    molstar: { roughness: 0.65, metalness: 0.05, bumpiness: 0.55 },
  },
  'iridescent-pearl': {
    id: 'iridescent-pearl',
    label: 'Iridescent Pearl',
    textureKind: null,
    defaults: {
      roughness: 0.22,
      metalness: 0.12,
      iridescence: 0.92,
      iridescenceIOR: 1.42,
      clearcoat: 0.65,
      clearcoatRoughness: 0.1,
      opacity: 1.0,
      textureScale: 1.5,
    },
    molstar: { roughness: 0.22, metalness: 0.15, bumpiness: 0.0 },
  },
  'emissive-glow': {
    id: 'emissive-glow',
    label: 'Emissive Glow',
    textureKind: null,
    defaults: {
      roughness: 0.25,
      metalness: 0.05,
      emissiveIntensity: 1.8,
      clearcoat: 0.15,
      opacity: 1.0,
      textureScale: 1.5,
    },
    molstar: { roughness: 0.25, metalness: 0.05, bumpiness: 0.0 },
  },
});

export const MATERIAL_TEXTURE_LIST = Object.freeze(
  Object.values(MATERIAL_TEXTURE_DEFINITIONS)
);

export const STUDIO_BACKGROUND_OPTIONS = Object.freeze([
  { id: 'white', label: 'Pure White Studio (#FFFFFF)', hex: '#ffffff' },
  { id: 'light-studio', label: 'Light Scientific (#F8FAFC)', hex: '#f8fafc' },
  { id: 'warm-paper', label: 'Warm Paper (#F5F2EB)', hex: '#f5f2eb' },
  { id: 'slate-dark', label: 'Slate Studio Dark (#161B23)', hex: '#161b23' },
  { id: 'obsidian', label: 'Obsidian Dark (#0D1118)', hex: '#0d1118' },
]);

export const STUDIO_LIGHTING_OPTIONS = Object.freeze([
  { id: 'sculpted-studio', label: 'Sculpted SSS & Shadow Studio' },
  { id: 'light-lab', label: 'Publication Light Lab' },
  { id: 'warm-studio', label: 'Warm Cinema Studio' },
  { id: 'dark-jewel', label: 'Dramatic Rim Jewel' },
]);

export const STUDIO_LIGHT_SLOT_META = Object.freeze([
  Object.freeze({ id: 'key', label: 'Key', badge: 'K', defaultColor: '#fff8ef' }),
  Object.freeze({ id: 'rim', label: 'Rim', badge: 'R', defaultColor: '#ffcfa0' }),
  Object.freeze({ id: 'fill', label: 'Fill', badge: 'F', defaultColor: '#e2eeff' }),
]);

export const STUDIO_LIGHT_RIG_BASE_RADIUS = 46.0;

/**
 * Converts studio basis coordinates `[sr (+right), su (+up), sf (+forward toward camera)]`
 * into spherical light coordinates `{ azimuthDeg, elevationDeg, distance }`.
 */
export function studioPosToSpherical(studioPos = [26, 34, 32], baseRadius = STUDIO_LIGHT_RIG_BASE_RADIUS) {
  const sr = Number(studioPos?.[0]) || 0;
  const su = Number(studioPos?.[1]) || 0;
  const sf = Number(studioPos?.[2]) || 0;
  const r = Math.hypot(sr, su, sf);
  if (r < 1e-6) {
    return { azimuthDeg: 0, elevationDeg: 45, distance: 1.0 };
  }
  const elRad = Math.asin(Math.max(-1, Math.min(1, su / r)));
  const azRad = Math.atan2(sr, sf);
  const azimuthDeg = Math.round(((azRad * 180) / Math.PI) * 10) / 10;
  const elevationDeg = Math.round(((elRad * 180) / Math.PI) * 10) / 10;
  const distance = Math.round(Math.max(0.55, Math.min(2.0, r / (baseRadius || 46.0))) * 100) / 100;
  return { azimuthDeg, elevationDeg, distance };
}

/**
 * Converts spherical studio light coordinates `{ azimuthDeg, elevationDeg, distance }`
 * into studio basis offsets `[sr (+right), su (+up), sf (+forward toward camera)]`.
 */
export function sphericalToStudioPos(
  { azimuthDeg = 40, elevationDeg = 42, distance = 1.0 } = {},
  baseRadius = STUDIO_LIGHT_RIG_BASE_RADIUS
) {
  const az = ((Number(azimuthDeg) || 0) * Math.PI) / 180;
  const el = (Math.max(-75, Math.min(85, Number(elevationDeg) || 0)) * Math.PI) / 180;
  const dist = Math.max(0.55, Math.min(2.0, Number(distance) || 1.0));
  const r = (baseRadius || 46.0) * dist;
  const cosEl = Math.cos(el);
  return [
    Math.round(r * cosEl * Math.sin(az) * 1000) / 1000,
    Math.round(r * Math.sin(el) * 1000) / 1000,
    Math.round(r * cosEl * Math.cos(az) * 1000) / 1000,
  ];
}

/**
 * Approximates blackbody color temperature (`2700K..10000K`) as a `#rrggbb` hex string.
 */
export function kelvinToHex(kelvin = 6500) {
  const k = Math.max(2000, Math.min(12000, Number(kelvin) || 6500)) / 100;
  let r;
  let g;
  let b;
  if (k <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(k) - 161.1195681661;
    b = k <= 19 ? 0 : 138.5177312231 * Math.log(k - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(k - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(k - 60, -0.0755148492);
    b = 255;
  }
  const ch = (v) =>
    Math.max(0, Math.min(255, Math.round(v)))
      .toString(16)
      .padStart(2, '0');
  return `#${ch(r)}${ch(g)}${ch(b)}`;
}

const LIGHTING_PRESET_BASE_RIGS = Object.freeze({
  'sculpted-studio': Object.freeze([
    Object.freeze({ id: 'key', enabled: true, ...studioPosToSpherical([30, 32, 16]), intensity: 1.0, size: 1.0, color: '#fff8ef' }),
    Object.freeze({ id: 'rim', enabled: true, ...studioPosToSpherical([-22, 18, -32]), intensity: 1.0, size: 1.0, color: '#ffcfa0' }),
    Object.freeze({ id: 'fill', enabled: true, ...studioPosToSpherical([-30, 14, 24]), intensity: 1.0, size: 1.0, color: '#e2eeff' }),
  ]),
  'light-lab': Object.freeze([
    Object.freeze({ id: 'key', enabled: true, ...studioPosToSpherical([26, 34, 32]), intensity: 1.0, size: 1.0, color: '#ffffff' }),
    Object.freeze({ id: 'rim', enabled: true, ...studioPosToSpherical([-28, 16, 22]), intensity: 1.0, size: 1.0, color: '#f4f8ff' }),
    Object.freeze({ id: 'fill', enabled: true, ...studioPosToSpherical([-20, -14, -26]), intensity: 1.0, size: 1.0, color: '#f8fafc' }),
  ]),
  'warm-studio': Object.freeze([
    Object.freeze({ id: 'key', enabled: true, ...studioPosToSpherical([28, 32, 30]), intensity: 1.0, size: 1.0, color: '#fff8f0' }),
    Object.freeze({ id: 'rim', enabled: true, ...studioPosToSpherical([-22, 14, -36]), intensity: 1.0, size: 1.0, color: '#ff8a47' }),
    Object.freeze({ id: 'fill', enabled: true, ...studioPosToSpherical([-24, -12, 26]), intensity: 1.0, size: 1.0, color: '#cfe4ff' }),
  ]),
  'dark-jewel': Object.freeze([
    Object.freeze({ id: 'key', enabled: true, ...studioPosToSpherical([28, 32, 28]), intensity: 1.0, size: 1.0, color: '#eef7ff' }),
    Object.freeze({ id: 'rim', enabled: true, ...studioPosToSpherical([-26, 16, -34]), intensity: 1.0, size: 1.0, color: '#7dd3fc' }),
    Object.freeze({ id: 'fill', enabled: true, ...studioPosToSpherical([-16, -24, 24]), intensity: 1.0, size: 1.0, color: '#ffd2b3' }),
  ]),
});

export const STUDIO_LIGHT_RIG_TEMPLATES = Object.freeze([
  Object.freeze({ id: 'preset', label: 'Default' }),
  Object.freeze({
    id: 'rembrandt',
    label: 'Rembrandt',
    lights: Object.freeze([
      Object.freeze({ id: 'key', enabled: true, azimuthDeg: 54, elevationDeg: 34, distance: 1.0, intensity: 1.35, size: 0.68, color: '#fff4e4' }),
      Object.freeze({ id: 'rim', enabled: true, azimuthDeg: -138, elevationDeg: 24, distance: 1.0, intensity: 1.15, size: 0.9, color: '#ffd2a6' }),
      Object.freeze({ id: 'fill', enabled: true, azimuthDeg: -58, elevationDeg: 10, distance: 1.15, intensity: 0.55, size: 1.35, color: '#dcebff' }),
    ]),
  }),
  Object.freeze({
    id: 'top-editorial',
    label: 'Top Editorial',
    lights: Object.freeze([
      Object.freeze({ id: 'key', enabled: true, azimuthDeg: 12, elevationDeg: 74, distance: 1.05, intensity: 1.15, size: 1.35, color: '#ffffff' }),
      Object.freeze({ id: 'rim', enabled: true, azimuthDeg: -162, elevationDeg: 18, distance: 1.0, intensity: 1.0, size: 1.1, color: '#f0f6ff' }),
      Object.freeze({ id: 'fill', enabled: true, azimuthDeg: -68, elevationDeg: 18, distance: 1.1, intensity: 0.8, size: 1.4, color: '#f8fafc' }),
    ]),
  }),
  Object.freeze({
    id: 'backlit-glass',
    label: 'Backlit Glass',
    lights: Object.freeze([
      Object.freeze({ id: 'key', enabled: true, azimuthDeg: 34, elevationDeg: 38, distance: 1.1, intensity: 0.78, size: 1.15, color: '#f8fcff' }),
      Object.freeze({ id: 'rim', enabled: true, azimuthDeg: -152, elevationDeg: 24, distance: 0.95, intensity: 1.85, size: 1.15, color: '#dbeafe' }),
      Object.freeze({ id: 'fill', enabled: true, azimuthDeg: 146, elevationDeg: 28, distance: 1.0, intensity: 1.45, size: 1.05, color: '#fff3e0' }),
    ]),
  }),
]);

export function createDefaultLightRig(lightingId = 'light-lab') {
  const baseLights = LIGHTING_PRESET_BASE_RIGS[lightingId] || LIGHTING_PRESET_BASE_RIGS['light-lab'];
  return {
    enabled: false,
    template: 'preset',
    lights: baseLights.map((l) => ({ ...l })),
  };
}

export function applyLightRigTemplate(templateId = 'preset', lightingId = 'light-lab') {
  const key = String(templateId || 'preset').trim().toLowerCase();
  if (key === 'preset') {
    return createDefaultLightRig(lightingId);
  }
  const tpl = STUDIO_LIGHT_RIG_TEMPLATES.find((t) => t.id === key);
  if (!tpl || !Array.isArray(tpl.lights)) {
    return createDefaultLightRig(lightingId);
  }
  return {
    enabled: true,
    template: tpl.id,
    lights: tpl.lights.map((l) => ({ ...l })),
  };
}

export function normalizeLightRig(raw = null, lightingId = 'light-lab') {
  const def = createDefaultLightRig(lightingId);
  if (!raw || typeof raw !== 'object') {
    return def;
  }
  const enabled = Boolean(raw.enabled);
  const rawTpl = String(raw.template ?? (enabled ? 'custom' : 'preset')).trim().toLowerCase();
  const validTpl =
    rawTpl === 'custom' || STUDIO_LIGHT_RIG_TEMPLATES.some((t) => t.id === rawTpl)
      ? rawTpl
      : (enabled ? 'custom' : 'preset');
  const inLights = Array.isArray(raw.lights) ? raw.lights : [];
  const lights = def.lights.map((baseL, idx) => {
    const src = inLights[idx] && typeof inLights[idx] === 'object' ? inLights[idx] : {};
    const azRaw = Number(src.azimuthDeg ?? src.azimuth_deg);
    let az = Number.isFinite(azRaw) ? azRaw : baseL.azimuthDeg;
    while (az > 180) az -= 360;
    while (az < -180) az += 360;
    const elRaw = Number(src.elevationDeg ?? src.elevation_deg);
    const el = Number.isFinite(elRaw) ? Math.max(-75, Math.min(85, elRaw)) : baseL.elevationDeg;
    const distRaw = Number(src.distance);
    const distance = Number.isFinite(distRaw)
      ? Math.round(Math.max(0.55, Math.min(2.0, distRaw)) * 100) / 100
      : baseL.distance;
    const intRaw = Number(src.intensity);
    const intensity = Number.isFinite(intRaw)
      ? Math.round(Math.max(0.0, Math.min(3.0, intRaw)) * 100) / 100
      : baseL.intensity;
    const sizeRaw = Number(src.size);
    const size = Number.isFinite(sizeRaw)
      ? Math.round(Math.max(0.35, Math.min(2.5, sizeRaw)) * 100) / 100
      : baseL.size;
    return {
      id: baseL.id,
      enabled: src.enabled !== undefined ? Boolean(src.enabled) : baseL.enabled,
      azimuthDeg: Math.round(az * 10) / 10,
      elevationDeg: Math.round(el * 10) / 10,
      distance,
      intensity,
      size,
      color: normalizeHexColor(src.color, baseL.color),
    };
  });
  return {
    enabled,
    template: enabled ? validTpl : 'preset',
    lights,
  };
}

export const SURFACE_MODE_OPTIONS = Object.freeze([
  { id: 'ses', label: 'SES (Connolly)' },
  { id: 'vdw', label: 'van der Waals' },
  { id: 'sas', label: 'SAS (Probe Center)' },
]);

export const LIGAND_STYLE_OPTIONS = Object.freeze([
  { id: 'sticks', label: 'Sticks', shortLabel: 'Sticks' },
  { id: 'ball-and-stick', label: 'Ball & Stick', shortLabel: 'Ball & Stick' },
  { id: 'spacefill', label: 'Spacefill (vdW)', shortLabel: 'Spacefill' },
  { id: 'surface', label: 'Surface', shortLabel: 'Surface' },
  { id: 'wire', label: 'Wire', shortLabel: 'Wire' },
]);

export const CRYSTAL_LIGAND_STYLE_OPTIONS = Object.freeze([
  { id: 'sticks', label: 'Slim Sticks', shortLabel: 'Slim' },
  { id: 'full-sticks', label: 'Full Sticks', shortLabel: 'Sticks' },
  { id: 'ball-and-stick', label: 'Ball & Stick', shortLabel: 'Ball & Stick' },
  { id: 'spacefill', label: 'Spacefill (vdW)', shortLabel: 'Spacefill' },
  { id: 'wire', label: 'Wire', shortLabel: 'Wire' },
]);

export const LIGAND_SURFACE_MODE_OPTIONS = Object.freeze([
  { id: 'ses', label: 'SES (Connolly)' },
  { id: 'vdw', label: 'van der Waals' },
]);

export const LIGAND_SURFACE_COLOR_OPTIONS = Object.freeze([
  { id: 'polarity', label: 'Element / Polarity' },
  { id: 'uniform', label: 'Uniform Color' },
]);

/**
 * Samples the 3-stop diverging ligand surface chemical polarity ramp:
 * `0.0` (Acceptor Oxygen #dc2626) -> `0.5` (Neutral Carbon #dde4ee) -> `1.0` (Donor Nitrogen #2563eb).
 */
export function sampleLigandPolarityRgb(t) {
  const u = Number.isFinite(Number(t)) ? Math.min(1, Math.max(0, Number(t))) : 0.5;
  const lerpCh = (a, b, k) => Math.round(a + (b - a) * k);
  if (u < 0.5) {
    const k = u / 0.5;
    return [lerpCh(220, 221, k), lerpCh(38, 228, k), lerpCh(38, 238, k)];
  }
  const k = (u - 0.5) / 0.5;
  return [lerpCh(221, 37, k), lerpCh(228, 99, k), lerpCh(238, 235, k)];
}

export function sampleLigandPolarityHex(t) {
  const [r, g, b] = sampleLigandPolarityRgb(t);
  const toHex = (n) => n.toString(16).padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

export const SURFACE_QUALITY_OPTIONS = Object.freeze([
  Object.freeze({
    id: 'fast',
    label: 'Fast (0.50 Å)',
    resolution: 0.50,
    smoothPasses: 3,
    molstarResolution: 0.50,
    molstarProbePositions: 36,
  }),
  Object.freeze({
    id: 'high',
    label: 'High (0.35 Å)',
    resolution: 0.35,
    smoothPasses: 5,
    molstarResolution: 0.35,
    molstarProbePositions: 60,
  }),
  Object.freeze({
    id: 'ultra',
    label: 'Ultra (0.28 Å)',
    resolution: 0.28,
    smoothPasses: 6,
    molstarResolution: 0.28,
    molstarProbePositions: 72,
  }),
  Object.freeze({
    id: 'pub',
    label: 'Publication (0.22 Å)',
    resolution: 0.22,
    smoothPasses: 7,
    molstarResolution: 0.22,
    molstarProbePositions: 84,
  }),
]);

export function resolveSurfaceQualitySpec(id) {
  const key = String(id ?? '').trim().toLowerCase();
  return SURFACE_QUALITY_OPTIONS.find((q) => q.id === key) || SURFACE_QUALITY_OPTIONS[1];
}

export const CARTOON_QUALITY_OPTIONS = Object.freeze([
  Object.freeze({
    id: 'fast',
    label: 'Fast (Low Poly)',
    subPerRes: 4,
    ringSegs: 12,
    molstarLinear: 4,
    molstarRadial: 10,
    molstarDetail: 0,
  }),
  Object.freeze({
    id: 'high',
    label: 'High (Smooth)',
    subPerRes: 8,
    ringSegs: 20,
    molstarLinear: 8,
    molstarRadial: 18,
    molstarDetail: 1,
  }),
  Object.freeze({
    id: 'ultra',
    label: 'Ultra (Fine)',
    subPerRes: 12,
    ringSegs: 28,
    molstarLinear: 14,
    molstarRadial: 26,
    molstarDetail: 2,
  }),
  Object.freeze({
    id: 'pub',
    label: 'Publication (Ultra)',
    subPerRes: 16,
    ringSegs: 36,
    molstarLinear: 20,
    molstarRadial: 36,
    molstarDetail: 3,
  }),
]);

export function resolveCartoonQualitySpec(id) {
  const key = String(id ?? '').trim().toLowerCase();
  return CARTOON_QUALITY_OPTIONS.find((q) => q.id === key) || CARTOON_QUALITY_OPTIONS[1];
}

export const VIEW_SHORTCUTS = Object.freeze({
  'pocket-focus': Object.freeze({
    cartoon: false,
    surface: false,
    pocket: true,
    ligand: true,
    crystalLigand: true,
    hbonds: true,
    metals: true,
  }),
  'full-complex': Object.freeze({
    cartoon: true,
    surface: false,
    pocket: true,
    ligand: true,
    crystalLigand: true,
    hbonds: true,
    metals: true,
  }),
  'surface-pocket': Object.freeze({
    cartoon: false,
    surface: true,
    pocket: true,
    ligand: true,
    crystalLigand: true,
    hbonds: true,
    metals: true,
  }),
});

export const DEFAULT_SSS_SURFACE_PRESET_ID = 'warm-beeswax';

export const SSS_SURFACE_PRESETS = Object.freeze([
  Object.freeze({
    id: 'warm-beeswax',
    label: 'Warm Beeswax Sculpt SSS (Default)',
    shortLabel: 'Warm Beeswax',
    swatch: '#ebd8be',
    accent: '#c27d3b',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.62,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#ebd8be',
      roughness: 0.34,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.12,
        transmission: 0.64,
        ior: 1.44,
        thickness: 5.5,
        attenuationColor: '#c27d3b',
        attenuationDistance: 2.0,
        scatterStrength: 0.95,
        scatterAnisotropy: 0.38,
        clearcoat: 0.35,
        clearcoatRoughness: 0.22,
      }),
    }),
  }),
  Object.freeze({
    id: 'glazed-ivory-porcelain',
    label: 'Glazed Ivory Porcelain SSS',
    shortLabel: 'Ivory Porcelain',
    swatch: '#f2eadc',
    accent: '#caa47c',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.60,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#f2eadc',
      roughness: 0.16,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.10,
        transmission: 0.36,
        ior: 1.48,
        thickness: 4.8,
        attenuationColor: '#caa47c',
        attenuationDistance: 2.2,
        scatterStrength: 0.86,
        scatterAnisotropy: 0.32,
        clearcoat: 0.92,
        clearcoatRoughness: 0.06,
      }),
    }),
  }),
  Object.freeze({
    id: 'bisque-matte-porcelain',
    label: 'Bisque Matte Porcelain SSS',
    shortLabel: 'Bisque Matte',
    swatch: '#eee4d4',
    accent: '#bf956d',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.68,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#eee4d4',
      roughness: 0.62,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.08,
        transmission: 0.42,
        ior: 1.40,
        thickness: 5.0,
        attenuationColor: '#bf956d',
        attenuationDistance: 1.9,
        scatterStrength: 0.90,
        scatterAnisotropy: 0.34,
        clearcoat: 0.06,
        clearcoatRoughness: 0.42,
      }),
    }),
  }),
  Object.freeze({
    id: 'translucent-honey-gel',
    label: 'Translucent Honey Gel SSS',
    shortLabel: 'Honey Gel',
    swatch: '#f7ebd8',
    accent: '#d99b52',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.42,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#f7ebd8',
      roughness: 0.10,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.25,
        transmission: 0.88,
        ior: 1.36,
        thickness: 5.8,
        attenuationColor: '#d99b52',
        attenuationDistance: 3.6,
        scatterStrength: 0.58,
        scatterAnisotropy: 0.55,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
      }),
    }),
  }),
  Object.freeze({
    id: 'milky-bio-hydrogel',
    label: 'Milky Bio-Hydrogel SSS',
    shortLabel: 'Milky Hydrogel',
    swatch: '#f4ede2',
    accent: '#d2b290',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.52,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#f4ede2',
      roughness: 0.22,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.22,
        transmission: 0.78,
        ior: 1.38,
        thickness: 5.4,
        attenuationColor: '#d2b290',
        attenuationDistance: 2.8,
        scatterStrength: 0.92,
        scatterAnisotropy: 0.48,
        clearcoat: 0.80,
        clearcoatRoughness: 0.10,
      }),
    }),
  }),
  Object.freeze({
    id: 'alabaster-marble',
    label: 'Alabaster Marble SSS',
    shortLabel: 'Alabaster',
    swatch: '#f5f2ed',
    accent: '#c9beb0',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.64,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#f5f2ed',
      roughness: 0.28,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.16,
        transmission: 0.52,
        ior: 1.49,
        thickness: 5.2,
        attenuationColor: '#c9beb0',
        attenuationDistance: 2.6,
        scatterStrength: 0.86,
        scatterAnisotropy: 0.34,
        clearcoat: 0.52,
        clearcoatRoughness: 0.14,
      }),
    }),
  }),
  Object.freeze({
    id: 'opalescent-pearl',
    label: 'Opalescent Pearl Porcelain SSS',
    shortLabel: 'Pearl Porcelain',
    swatch: '#f2ebe4',
    accent: '#d1b3a0',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.56,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#f2ebe4',
      roughness: 0.18,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.14,
        transmission: 0.46,
        ior: 1.46,
        thickness: 4.8,
        attenuationColor: '#d1b3a0',
        attenuationDistance: 2.3,
        scatterStrength: 0.84,
        scatterAnisotropy: 0.36,
        clearcoat: 0.85,
        clearcoatRoughness: 0.07,
        iridescence: 0.88,
        iridescenceIOR: 1.38,
      }),
    }),
  }),
  Object.freeze({
    id: 'frosted-glacier-gel',
    label: 'Frosted Glacier Bio-Gel SSS',
    shortLabel: 'Glacier Gel',
    swatch: '#ebf2f7',
    accent: '#8eb5cb',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.48,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#ebf2f7',
      roughness: 0.22,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.24,
        transmission: 0.82,
        ior: 1.35,
        thickness: 5.6,
        attenuationColor: '#8eb5cb',
        attenuationDistance: 3.4,
        scatterStrength: 0.74,
        scatterAnisotropy: 0.50,
        clearcoat: 0.88,
        clearcoatRoughness: 0.08,
      }),
    }),
  }),
  Object.freeze({
    id: 'celadon-jade-porcelain',
    label: 'Celadon Jade Porcelain SSS',
    shortLabel: 'Celadon Jade',
    swatch: '#e5eee8',
    accent: '#6da38b',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.55,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#e5eee8',
      roughness: 0.20,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.18,
        transmission: 0.62,
        ior: 1.46,
        thickness: 5.4,
        attenuationColor: '#6da38b',
        attenuationDistance: 2.6,
        scatterStrength: 0.88,
        scatterAnisotropy: 0.40,
        clearcoat: 0.86,
        clearcoatRoughness: 0.07,
      }),
    }),
  }),
  Object.freeze({
    id: 'rose-quartz-gel',
    label: 'Rose Quartz Crystal Gel SSS',
    shortLabel: 'Rose Quartz',
    swatch: '#f6e8e2',
    accent: '#d98e7c',
    lighting: 'light-lab',
    castShadows: true,
    ambientOcclusion: 0.52,
    surface: Object.freeze({
      material: 'organic-sss',
      colorMode: 'uniform',
      color: '#f6e8e2',
      roughness: 0.16,
      metalness: 0.0,
      opacity: 1.0,
      sssProfile: Object.freeze({
        albedoLift: 0.20,
        transmission: 0.74,
        ior: 1.42,
        thickness: 5.4,
        attenuationColor: '#d98e7c',
        attenuationDistance: 2.9,
        scatterStrength: 0.82,
        scatterAnisotropy: 0.44,
        clearcoat: 0.90,
        clearcoatRoughness: 0.06,
      }),
    }),
  }),
]);

export function resolveSssSurfacePreset(id) {
  const key = String(id ?? '').trim().toLowerCase();
  return SSS_SURFACE_PRESETS.find((p) => p.id === key) || SSS_SURFACE_PRESETS[0];
}

export const MATERIAL_SUBPRESETS = Object.freeze({
  'satin-studio': Object.freeze([
    Object.freeze({
      id: 'soft-lab-polymer',
      label: 'Soft Lab Polymer (Default)',
      shortLabel: 'Lab Polymer',
      swatch: '#4e8aa6',
      accent: '#2c5d75',
      color: '#4e8aa6',
      roughness: 0.34,
      metalness: 0.04,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.22, clearcoatRoughness: 0.22 }),
    }),
    Object.freeze({
      id: 'silk-ribbon-satin',
      label: 'Silk Ribbon Satin',
      shortLabel: 'Silk Ribbon',
      swatch: '#5ea69b',
      accent: '#2d6e66',
      color: '#5ea69b',
      roughness: 0.28,
      metalness: 0.05,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        clearcoat: 0.14,
        clearcoatRoughness: 0.28,
        sheen: 0.68,
        sheenRoughness: 0.34,
      }),
    }),
    Object.freeze({
      id: 'eggshell-architectural',
      label: 'Eggshell Architectural Satin',
      shortLabel: 'Eggshell',
      swatch: '#e8e4dc',
      accent: '#b8b0a2',
      color: '#e8e4dc',
      roughness: 0.48,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.08, clearcoatRoughness: 0.44 }),
    }),
    Object.freeze({
      id: 'soft-touch-silicone',
      label: 'Soft-Touch Medical Silicone',
      shortLabel: 'Soft Silicone',
      swatch: '#6b8ea3',
      accent: '#3e5e73',
      color: '#6b8ea3',
      roughness: 0.52,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        clearcoat: 0.18,
        clearcoatRoughness: 0.56,
        sheen: 0.42,
        sheenRoughness: 0.58,
      }),
    }),
    Object.freeze({
      id: 'pearl-anodized-satin',
      label: 'Pearl Anodized Satin',
      shortLabel: 'Anodized Satin',
      swatch: '#94a3b8',
      accent: '#475569',
      color: '#94a3b8',
      roughness: 0.30,
      metalness: 0.36,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.36, clearcoatRoughness: 0.24, anisotropy: 0.32 }),
    }),
    Object.freeze({
      id: 'warm-satin-ceramic',
      label: 'Warm Satin Ceramic',
      shortLabel: 'Satin Ceramic',
      swatch: '#e7dac7',
      accent: '#be9f78',
      color: '#e7dac7',
      roughness: 0.32,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.42, clearcoatRoughness: 0.18 }),
    }),
  ]),
  'glossy-enamel': Object.freeze([
    Object.freeze({
      id: 'ceramic-enamel-glaze',
      label: 'Ceramic Enamel Glaze (Default)',
      shortLabel: 'Enamel Glaze',
      swatch: '#0ea5e9',
      accent: '#0369a1',
      color: '#0ea5e9',
      roughness: 0.14,
      metalness: 0.06,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.85, clearcoatRoughness: 0.06 }),
    }),
    Object.freeze({
      id: 'piano-lacquer',
      label: 'Piano Mirror Lacquer',
      shortLabel: 'Piano Lacquer',
      swatch: '#1e293b',
      accent: '#020617',
      color: '#1e293b',
      roughness: 0.06,
      metalness: 0.04,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 1.0, clearcoatRoughness: 0.02 }),
    }),
    Object.freeze({
      id: 'automotive-clearcoat',
      label: 'Automotive Metallic Clearcoat',
      shortLabel: 'Auto Clearcoat',
      swatch: '#2563eb',
      accent: '#1d4ed8',
      color: '#2563eb',
      roughness: 0.18,
      metalness: 0.42,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 1.0, clearcoatRoughness: 0.04 }),
    }),
    Object.freeze({
      id: 'acrylic-resin-gloss',
      label: 'Optical Acrylic Resin',
      shortLabel: 'Acrylic Resin',
      swatch: '#f59e0b',
      accent: '#b45309',
      color: '#f59e0b',
      roughness: 0.10,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.94, clearcoatRoughness: 0.04, ior: 1.49 }),
    }),
    Object.freeze({
      id: 'wet-bio-membrane',
      label: 'Wet Bio-Membrane Gloss',
      shortLabel: 'Wet Membrane',
      swatch: '#10b981',
      accent: '#047857',
      color: '#10b981',
      roughness: 0.22,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.96, clearcoatRoughness: 0.08, sheen: 0.24, sheenRoughness: 0.25 }),
    }),
    Object.freeze({
      id: 'candy-coat-metallic',
      label: 'Candy Coat Metallic',
      shortLabel: 'Candy Coat',
      swatch: '#e11d48',
      accent: '#881337',
      color: '#e11d48',
      roughness: 0.16,
      metalness: 0.58,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 1.0, clearcoatRoughness: 0.05, iridescence: 0.28, iridescenceIOR: 1.45 }),
    }),
  ]),
  'matte-clay': Object.freeze([
    Object.freeze({
      id: 'warm-sculptors-clay',
      label: "Warm Sculptor's Clay (Default)",
      shortLabel: 'Sculptor Clay',
      swatch: '#e5d8c5',
      accent: '#b89f80',
      color: '#e5d8c5',
      roughness: 0.78,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 2.0,
      materialProfile: Object.freeze({ clearcoat: 0.0, clearcoatRoughness: 0.45, normalScale: 0.45 }),
    }),
    Object.freeze({
      id: 'terracotta-ceramic',
      label: 'Terracotta Ceramic Clay',
      shortLabel: 'Terracotta',
      swatch: '#c97855',
      accent: '#8c472a',
      color: '#c97855',
      roughness: 0.84,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 2.6,
      materialProfile: Object.freeze({ clearcoat: 0.0, clearcoatRoughness: 0.5, normalScale: 0.72 }),
    }),
    Object.freeze({
      id: 'plaster-gypsum-chalk',
      label: 'Plaster / Gypsum Chalk',
      shortLabel: 'Gypsum Chalk',
      swatch: '#f3f1ec',
      accent: '#d0cbc0',
      color: '#f3f1ec',
      roughness: 0.94,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 3.0,
      materialProfile: Object.freeze({ clearcoat: 0.0, clearcoatRoughness: 0.6, normalScale: 0.52 }),
    }),
    Object.freeze({
      id: 'dry-polymer-clay',
      label: 'Smooth Dry Polymer Clay',
      shortLabel: 'Polymer Clay',
      swatch: '#dcd4c8',
      accent: '#a99e8e',
      color: '#dcd4c8',
      roughness: 0.68,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.4,
      materialProfile: Object.freeze({ clearcoat: 0.04, clearcoatRoughness: 0.42, normalScale: 0.24 }),
    }),
    Object.freeze({
      id: 'sandstone-matte',
      label: 'Fine Sandstone Clay',
      shortLabel: 'Sandstone',
      swatch: '#d9c2a3',
      accent: '#9f825e',
      color: '#d9c2a3',
      roughness: 0.88,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 3.6,
      materialProfile: Object.freeze({ clearcoat: 0.0, clearcoatRoughness: 0.55, normalScale: 0.86 }),
    }),
    Object.freeze({
      id: 'charcoal-slate-clay',
      label: 'Charcoal Slate Clay',
      shortLabel: 'Charcoal Clay',
      swatch: '#47505c',
      accent: '#232830',
      color: '#47505c',
      roughness: 0.82,
      metalness: 0.02,
      opacity: 1.0,
      textureScale: 2.4,
      materialProfile: Object.freeze({ clearcoat: 0.0, clearcoatRoughness: 0.5, normalScale: 0.62 }),
    }),
  ]),
  porcelain: Object.freeze([
    Object.freeze({
      id: 'museum-white-ceramic',
      label: 'Museum White Ceramic (Default)',
      shortLabel: 'Museum White',
      swatch: '#f5f6f8',
      accent: '#cbd5e1',
      color: '#f5f6f8',
      roughness: 0.18,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.78, clearcoatRoughness: 0.07 }),
    }),
    Object.freeze({
      id: 'bone-china-ivory',
      label: 'Bone China Ivory',
      shortLabel: 'Bone China',
      swatch: '#f4eee2',
      accent: '#d6c7b0',
      color: '#f4eee2',
      roughness: 0.14,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.92, clearcoatRoughness: 0.05 }),
    }),
    Object.freeze({
      id: 'celadon-ceramic-glaze',
      label: 'Celadon Ceramic Glaze',
      shortLabel: 'Celadon Glaze',
      swatch: '#d5e5dc',
      accent: '#7ca892',
      color: '#d5e5dc',
      roughness: 0.12,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.96, clearcoatRoughness: 0.04 }),
    }),
    Object.freeze({
      id: 'satin-bone-matte',
      label: 'Satin Bone Matte Porcelain',
      shortLabel: 'Satin Bone',
      swatch: '#ede8df',
      accent: '#c2b8a8',
      color: '#ede8df',
      roughness: 0.36,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.34, clearcoatRoughness: 0.22 }),
    }),
    Object.freeze({
      id: 'warm-cream-faience',
      label: 'Warm Cream Faience',
      shortLabel: 'Cream Faience',
      swatch: '#efe1c9',
      accent: '#c5a474',
      color: '#efe1c9',
      roughness: 0.20,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.84, clearcoatRoughness: 0.09 }),
    }),
    Object.freeze({
      id: 'kintsugi-obsidian-glaze',
      label: 'Kintsugi Obsidian Glaze',
      shortLabel: 'Obsidian Glaze',
      swatch: '#262b34',
      accent: '#0f1218',
      color: '#262b34',
      roughness: 0.12,
      metalness: 0.06,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.98, clearcoatRoughness: 0.04 }),
    }),
  ]),
  'brushed-metal': Object.freeze([
    Object.freeze({
      id: 'brushed-titanium',
      label: 'Brushed Titanium (Default)',
      shortLabel: 'Titanium',
      swatch: '#9aa4b0',
      accent: '#596370',
      color: '#9aa4b0',
      roughness: 0.30,
      metalness: 0.92,
      opacity: 1.0,
      textureScale: 2.5,
      materialProfile: Object.freeze({ clearcoat: 0.18, clearcoatRoughness: 0.16, anisotropy: 0.72, normalScale: 0.55 }),
    }),
    Object.freeze({
      id: 'brushed-aluminum',
      label: 'Brushed Anodized Aluminum',
      shortLabel: 'Aluminum',
      swatch: '#d5dde6',
      accent: '#919fae',
      color: '#d5dde6',
      roughness: 0.24,
      metalness: 0.94,
      opacity: 1.0,
      textureScale: 3.0,
      materialProfile: Object.freeze({ clearcoat: 0.24, clearcoatRoughness: 0.14, anisotropy: 0.78, normalScale: 0.42 }),
    }),
    Object.freeze({
      id: 'surgical-steel-316l',
      label: 'Surgical Stainless Steel 316L',
      shortLabel: 'Steel 316L',
      swatch: '#bcc5cf',
      accent: '#6f7a88',
      color: '#bcc5cf',
      roughness: 0.22,
      metalness: 0.96,
      opacity: 1.0,
      textureScale: 3.5,
      materialProfile: Object.freeze({ clearcoat: 0.28, clearcoatRoughness: 0.12, anisotropy: 0.82, normalScale: 0.38 }),
    }),
    Object.freeze({
      id: 'brushed-champagne-gold',
      label: 'Brushed Champagne Gold',
      shortLabel: 'Champagne Gold',
      swatch: '#dec28a',
      accent: '#9e7c3e',
      color: '#dec28a',
      roughness: 0.28,
      metalness: 0.95,
      opacity: 1.0,
      textureScale: 2.8,
      materialProfile: Object.freeze({ clearcoat: 0.22, clearcoatRoughness: 0.16, anisotropy: 0.70, normalScale: 0.48 }),
    }),
    Object.freeze({
      id: 'brushed-copper',
      label: 'Brushed Warm Copper',
      shortLabel: 'Brushed Copper',
      swatch: '#d68963',
      accent: '#8f4a28',
      color: '#d68963',
      roughness: 0.30,
      metalness: 0.94,
      opacity: 1.0,
      textureScale: 2.6,
      materialProfile: Object.freeze({ clearcoat: 0.16, clearcoatRoughness: 0.18, anisotropy: 0.68, normalScale: 0.56 }),
    }),
    Object.freeze({
      id: 'gunmetal-dark-steel',
      label: 'Gunmetal Dark Brushed Steel',
      shortLabel: 'Gunmetal',
      swatch: '#4a5360',
      accent: '#1f242c',
      color: '#4a5360',
      roughness: 0.34,
      metalness: 0.90,
      opacity: 1.0,
      textureScale: 2.8,
      materialProfile: Object.freeze({ clearcoat: 0.18, clearcoatRoughness: 0.20, anisotropy: 0.64, normalScale: 0.60 }),
    }),
  ]),
  'polished-metal': Object.freeze([
    Object.freeze({
      id: 'mirror-chrome',
      label: 'Mirror Chrome (Default)',
      shortLabel: 'Mirror Chrome',
      swatch: '#e2e8f0',
      accent: '#94a3b8',
      color: '#e2e8f0',
      roughness: 0.06,
      metalness: 0.99,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.60, clearcoatRoughness: 0.03 }),
    }),
    Object.freeze({
      id: 'polished-gold-24k',
      label: '24K Polished Gold',
      shortLabel: '24K Gold',
      swatch: '#f2c14e',
      accent: '#b47c14',
      color: '#f2c14e',
      roughness: 0.10,
      metalness: 0.98,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.45, clearcoatRoughness: 0.05 }),
    }),
    Object.freeze({
      id: 'rose-gold',
      label: 'Polished Rose Gold',
      shortLabel: 'Rose Gold',
      swatch: '#e6a593',
      accent: '#a95f4c',
      color: '#e6a593',
      roughness: 0.12,
      metalness: 0.97,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.44, clearcoatRoughness: 0.06 }),
    }),
    Object.freeze({
      id: 'polished-platinum',
      label: 'Polished Silver / Platinum',
      shortLabel: 'Platinum',
      swatch: '#eef2f6',
      accent: '#a3b1c2',
      color: '#eef2f6',
      roughness: 0.09,
      metalness: 0.98,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.50, clearcoatRoughness: 0.04 }),
    }),
    Object.freeze({
      id: 'polished-copper-bronze',
      label: 'Polished Copper / Bronze',
      shortLabel: 'Copper Bronze',
      swatch: '#d98456',
      accent: '#8a441f',
      color: '#d98456',
      roughness: 0.14,
      metalness: 0.96,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.40, clearcoatRoughness: 0.08 }),
    }),
    Object.freeze({
      id: 'black-chrome-hematite',
      label: 'Black Chrome / Hematite',
      shortLabel: 'Black Chrome',
      swatch: '#38414f',
      accent: '#11161f',
      color: '#38414f',
      roughness: 0.08,
      metalness: 0.96,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ clearcoat: 0.65, clearcoatRoughness: 0.04 }),
    }),
  ]),
  'frosted-glass': Object.freeze([
    Object.freeze({
      id: 'frosted-lab-glass',
      label: 'Frosted Laboratory Glass (Default)',
      shortLabel: 'Lab Glass',
      swatch: '#eef6fc',
      accent: '#7dd3fc',
      color: '#eef6fc',
      roughness: 0.16,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        ior: 1.45,
        transmission: 0.95,
        thickness: 0.0,
        attenuationDistance: 14.0,
        fresnelFalloff: 0.72,
        dispersion: 0.0,
        clearcoat: 0.75,
        clearcoatRoughness: 0.06,
      }),
    }),
    Object.freeze({
      id: 'crystal-clear-quartz',
      label: 'Crystal Clear Optical Quartz',
      shortLabel: 'Clear Quartz',
      swatch: '#ffffff',
      accent: '#cbd5e1',
      color: '#ffffff',
      roughness: 0.0,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        ior: 1.52,
        transmission: 1.0,
        thickness: 0.0,
        attenuationDistance: 20.0,
        attenuationColor: '#f1f5f9',
        fresnelFalloff: 0.88,
        dispersion: 0.45,
        clearcoat: 1.0,
        clearcoatRoughness: 0.01,
      }),
    }),
    Object.freeze({
      id: 'sea-glass-mist',
      label: 'Sea Glass Mist',
      shortLabel: 'Sea Glass',
      swatch: '#d5f2ea',
      accent: '#5fb8a7',
      color: '#d5f2ea',
      roughness: 0.24,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        ior: 1.42,
        transmission: 0.92,
        thickness: 0.0,
        attenuationDistance: 8.5,
        attenuationColor: '#67c2b0',
        fresnelFalloff: 0.58,
        dispersion: 0.0,
        clearcoat: 0.42,
        clearcoatRoughness: 0.20,
      }),
    }),
    Object.freeze({
      id: 'optical-ice-crystal',
      label: 'Optical Ice Crystal',
      shortLabel: 'Ice Crystal',
      swatch: '#e0f2fe',
      accent: '#60a5fa',
      color: '#e0f2fe',
      roughness: 0.02,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        ior: 1.31,
        transmission: 0.99,
        thickness: 0.0,
        attenuationDistance: 12.0,
        attenuationColor: '#93c5fd',
        fresnelFalloff: 0.84,
        dispersion: 0.28,
        clearcoat: 0.96,
        clearcoatRoughness: 0.02,
      }),
    }),
    Object.freeze({
      id: 'smoked-architectural-glass',
      label: 'Smoked Architectural Glass',
      shortLabel: 'Smoked Glass',
      swatch: '#64748b',
      accent: '#1e293b',
      color: '#64748b',
      roughness: 0.04,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        ior: 1.50,
        transmission: 0.86,
        thickness: 0.0,
        attenuationDistance: 4.5,
        attenuationColor: '#334155',
        fresnelFalloff: 0.86,
        dispersion: 0.0,
        clearcoat: 0.95,
        clearcoatRoughness: 0.03,
      }),
    }),
    Object.freeze({
      id: 'ghost-pocket-veil',
      label: 'Ghost Pocket Veil (Fresnel Shell)',
      shortLabel: 'Ghost Veil',
      swatch: '#f4f8fc',
      accent: '#94a3b8',
      color: '#f4f8fc',
      roughness: 0.02,
      metalness: 0.0,
      opacity: 0.82,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        ior: 1.16,
        transmission: 0.98,
        thickness: 0.0,
        attenuationDistance: 22.0,
        fresnelFalloff: 0.92,
        dispersion: 0.0,
        clearcoat: 0.88,
        clearcoatRoughness: 0.04,
      }),
    }),
  ]),
  'organic-sss': SSS_SURFACE_PRESETS,
  'velvet-matte': Object.freeze([
    Object.freeze({
      id: 'plush-velvet',
      label: 'Plush Velvet (Default)',
      shortLabel: 'Plush Velvet',
      swatch: '#6d4c7d',
      accent: '#3b2447',
      color: '#6d4c7d',
      roughness: 0.74,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 3.0,
      materialProfile: Object.freeze({ sheen: 1.0, sheenRoughness: 0.42, normalScale: 0.65 }),
    }),
    Object.freeze({
      id: 'microfiber-suede',
      label: 'Microfiber Suede / Alcantara',
      shortLabel: 'Suede',
      swatch: '#9c836c',
      accent: '#5e4b3a',
      color: '#9c836c',
      roughness: 0.80,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 4.2,
      materialProfile: Object.freeze({ sheen: 0.76, sheenRoughness: 0.56, normalScale: 0.48 }),
    }),
    Object.freeze({
      id: 'brushed-wool-felt',
      label: 'Brushed Wool Felt',
      shortLabel: 'Wool Felt',
      swatch: '#8c96a4',
      accent: '#4d5664',
      color: '#8c96a4',
      roughness: 0.90,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 3.6,
      materialProfile: Object.freeze({ sheen: 0.64, sheenRoughness: 0.72, normalScale: 0.78 }),
    }),
    Object.freeze({
      id: 'raw-linen-weave',
      label: 'Raw Linen Weave',
      shortLabel: 'Raw Linen',
      swatch: '#dfd5c3',
      accent: '#a7977e',
      color: '#dfd5c3',
      roughness: 0.84,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 2.2,
      materialProfile: Object.freeze({ sheen: 0.45, sheenRoughness: 0.68, normalScale: 0.92 }),
    }),
    Object.freeze({
      id: 'peach-skin-bio-matte',
      label: 'Peach-Skin Bio Matte',
      shortLabel: 'Peach-Skin',
      swatch: '#e8cbb8',
      accent: '#bd9075',
      color: '#e8cbb8',
      roughness: 0.66,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 4.8,
      materialProfile: Object.freeze({ sheen: 0.82, sheenRoughness: 0.36, normalScale: 0.28 }),
    }),
  ]),
  'micro-grain': Object.freeze([
    Object.freeze({
      id: 'carrara-marble-grain',
      label: 'Carrara Marble Grain (Default)',
      shortLabel: 'Carrara Marble',
      swatch: '#ecebe7',
      accent: '#b9b6ae',
      color: '#ecebe7',
      roughness: 0.42,
      metalness: 0.02,
      opacity: 1.0,
      textureScale: 2.8,
      materialProfile: Object.freeze({ clearcoat: 0.24, clearcoatRoughness: 0.26, normalScale: 0.38 }),
    }),
    Object.freeze({
      id: 'travertine-limestone',
      label: 'Travertine Limestone',
      shortLabel: 'Travertine',
      swatch: '#dfd0b8',
      accent: '#a48f6e',
      color: '#dfd0b8',
      roughness: 0.70,
      metalness: 0.0,
      opacity: 1.0,
      textureScale: 3.4,
      materialProfile: Object.freeze({ clearcoat: 0.04, clearcoatRoughness: 0.48, normalScale: 0.78 }),
    }),
    Object.freeze({
      id: 'raw-concrete',
      label: 'Raw Architectural Concrete',
      shortLabel: 'Raw Concrete',
      swatch: '#a8afb8',
      accent: '#646c77',
      color: '#a8afb8',
      roughness: 0.82,
      metalness: 0.02,
      opacity: 1.0,
      textureScale: 3.8,
      materialProfile: Object.freeze({ clearcoat: 0.0, clearcoatRoughness: 0.55, normalScale: 0.72 }),
    }),
    Object.freeze({
      id: 'fine-granite',
      label: 'Fine Speckled Granite',
      shortLabel: 'Fine Granite',
      swatch: '#7d8691',
      accent: '#3f4752',
      color: '#7d8691',
      roughness: 0.54,
      metalness: 0.08,
      opacity: 1.0,
      textureScale: 4.5,
      materialProfile: Object.freeze({ clearcoat: 0.16, clearcoatRoughness: 0.30, normalScale: 0.66 }),
    }),
    Object.freeze({
      id: 'volcanic-basalt',
      label: 'Volcanic Basalt Stone',
      shortLabel: 'Basalt',
      swatch: '#3c424b',
      accent: '#181c22',
      color: '#3c424b',
      roughness: 0.76,
      metalness: 0.06,
      opacity: 1.0,
      textureScale: 4.0,
      materialProfile: Object.freeze({ clearcoat: 0.04, clearcoatRoughness: 0.45, normalScale: 0.92 }),
    }),
  ]),
  'iridescent-pearl': Object.freeze([
    Object.freeze({
      id: 'akoya-mother-of-pearl',
      label: 'Akoya Mother-of-Pearl (Default)',
      shortLabel: 'Akoya Pearl',
      swatch: '#f2edf5',
      accent: '#c4b5d6',
      color: '#f2edf5',
      roughness: 0.20,
      metalness: 0.10,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        iridescence: 0.90,
        iridescenceIOR: 1.38,
        iridescenceThicknessMinimum: 140,
        iridescenceThicknessMaximum: 420,
        clearcoat: 0.72,
        clearcoatRoughness: 0.08,
      }),
    }),
    Object.freeze({
      id: 'soap-bubble-film',
      label: 'Soap Bubble Thin-Film',
      shortLabel: 'Bubble Film',
      swatch: '#e0f2fe',
      accent: '#f472b6',
      color: '#e0f2fe',
      roughness: 0.08,
      metalness: 0.04,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        iridescence: 1.0,
        iridescenceIOR: 1.33,
        iridescenceThicknessMinimum: 100,
        iridescenceThicknessMaximum: 620,
        clearcoat: 0.95,
        clearcoatRoughness: 0.03,
      }),
    }),
    Object.freeze({
      id: 'morpho-beetle-carapace',
      label: 'Morpho Wing / Beetle Carapace',
      shortLabel: 'Beetle Wing',
      swatch: '#0d9488',
      accent: '#4f46e5',
      color: '#0d9488',
      roughness: 0.18,
      metalness: 0.62,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        iridescence: 1.0,
        iridescenceIOR: 1.56,
        iridescenceThicknessMinimum: 180,
        iridescenceThicknessMaximum: 480,
        clearcoat: 0.85,
        clearcoatRoughness: 0.06,
      }),
    }),
    Object.freeze({
      id: 'milky-fire-opal',
      label: 'Milky Fire Opal',
      shortLabel: 'Fire Opal',
      swatch: '#f6efe6',
      accent: '#f59e0b',
      color: '#f6efe6',
      roughness: 0.24,
      metalness: 0.06,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        iridescence: 0.86,
        iridescenceIOR: 1.45,
        iridescenceThicknessMinimum: 200,
        iridescenceThicknessMaximum: 520,
        clearcoat: 0.68,
        clearcoatRoughness: 0.12,
      }),
    }),
    Object.freeze({
      id: 'dichroic-titanium',
      label: 'Heat-Treated Dichroic Titanium',
      shortLabel: 'Dichroic Ti',
      swatch: '#6366f1',
      accent: '#06b6d4',
      color: '#6366f1',
      roughness: 0.14,
      metalness: 0.84,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({
        iridescence: 1.0,
        iridescenceIOR: 1.72,
        iridescenceThicknessMinimum: 160,
        iridescenceThicknessMaximum: 540,
        clearcoat: 0.78,
        clearcoatRoughness: 0.06,
      }),
    }),
  ]),
  'emissive-glow': Object.freeze([
    Object.freeze({
      id: 'soft-bioluminescence',
      label: 'Soft Bioluminescence (Default)',
      shortLabel: 'Bioluminescent',
      swatch: '#38bdf8',
      accent: '#0284c7',
      color: '#38bdf8',
      roughness: 0.28,
      metalness: 0.02,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ emissiveIntensity: 1.15, clearcoat: 0.18, clearcoatRoughness: 0.20 }),
    }),
    Object.freeze({
      id: 'fluorescence-dye',
      label: 'Fluorescence Probe Dye',
      shortLabel: 'Fluorescent',
      swatch: '#22c55e',
      accent: '#15803d',
      color: '#22c55e',
      roughness: 0.22,
      metalness: 0.04,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ emissiveIntensity: 2.2, clearcoat: 0.22, clearcoatRoughness: 0.16 }),
    }),
    Object.freeze({
      id: 'neon-laser-filament',
      label: 'Neon Laser Filament',
      shortLabel: 'Neon Laser',
      swatch: '#06b6d4',
      accent: '#0891b2',
      color: '#06b6d4',
      roughness: 0.14,
      metalness: 0.05,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ emissiveIntensity: 3.4, clearcoat: 0.30, clearcoatRoughness: 0.10 }),
    }),
    Object.freeze({
      id: 'warm-amber-filament',
      label: 'Warm Amber Filament',
      shortLabel: 'Amber Glow',
      swatch: '#fbbf24',
      accent: '#d97706',
      color: '#fbbf24',
      roughness: 0.24,
      metalness: 0.04,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ emissiveIntensity: 1.65, clearcoat: 0.20, clearcoatRoughness: 0.18 }),
    }),
    Object.freeze({
      id: 'subtle-rim-indicator',
      label: 'Subtle Scientific Indicator',
      shortLabel: 'Subtle Glow',
      swatch: '#60a5fa',
      accent: '#1d4ed8',
      color: '#60a5fa',
      roughness: 0.34,
      metalness: 0.02,
      opacity: 1.0,
      textureScale: 1.5,
      materialProfile: Object.freeze({ emissiveIntensity: 0.65, clearcoat: 0.12, clearcoatRoughness: 0.26 }),
    }),
  ]),
});

export function getMaterialSubPresets(materialId) {
  const key = String(materialId ?? '').trim().toLowerCase();
  return MATERIAL_SUBPRESETS[key] || MATERIAL_SUBPRESETS['satin-studio'];
}

export function resolveMaterialSubPreset(materialId, subPresetId) {
  const list = getMaterialSubPresets(materialId);
  const key = String(subPresetId ?? '').trim().toLowerCase();
  return list.find((p) => p.id === key) || list[0];
}

export const STUDIO_STYLE_PRESETS = Object.freeze([
  { id: 'active-scene', label: '0. Active Scene (Exact View)' },
  { id: 'clay-matte-surface', label: '1. Warm Beeswax SSS + Soft AO' },
  { id: 'pocket-publication', label: '2. Pocket Publication (White Studio)' },
  { id: 'chimerax-porcelain', label: '3. Porcelain Publication Studio (Light)' },
  { id: 'waxy-sss', label: '4. Waxy Organic SSS + Gold Metal' },
  { id: 'frosted-glass', label: '5. Frosted Crystal Glass + Mirror Metal' },
  { id: 'jade-sss', label: '6. Liquid Jade SSS + Copper (Light)' },
  { id: 'gold-obsidian', label: '7. Obsidian & Gold + Ruby Crystal' },
]);

function clamp01(val, fallback) {
  const num = Number(val);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(1.0, Math.max(0.0, num));
}

function clampScale(val, fallback = 1.5) {
  const num = Number(val);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(12.0, Math.max(0.25, num));
}

function normalizeHexColor(val, fallback = '#64748b') {
  if (typeof val === 'number' && Number.isFinite(val)) {
    return `#${(val >>> 0).toString(16).padStart(6, '0').slice(-6)}`;
  }
  const s = String(val || '').trim();
  if (/^#[0-9a-fA-F]{6}$/.test(s)) {
    return s.toLowerCase();
  }
  if (/^[0-9a-fA-F]{6}$/.test(s)) {
    return `#${s.toLowerCase()}`;
  }
  return fallback;
}

function formatResidueTitle3(resName) {
  const clean = String(resName || '').trim() || 'UNK';
  const upper = clean.toUpperCase();
  return upper[0] + upper.slice(1).toLowerCase();
}

/**
 * Formats a canonical residue label according to user preference.
 * Default format (`title3_num`) produces e.g. `Asp18`.
 *
 * @param {object} residue
 * @param {{ format?: string, customTemplate?: string }} [options]
 * @returns {string}
 */
export function formatResidueLabel(residue, options = {}) {
  if (!residue || typeof residue !== 'object') return '';
  const rawRes = String(residue.res_name ?? residue.resName ?? 'UNK').trim() || 'UNK';
  const upper3 = rawRes.toUpperCase();
  const title3 = formatResidueTitle3(upper3);
  const code1 = String(residue.code1 ?? upper3[0] ?? 'X').trim().toUpperCase() || 'X';
  const chain = String(residue.chain ?? '').trim();
  const seqRaw = residue.res_seq ?? residue.resSeq;
  const seqStr = seqRaw !== undefined && seqRaw !== null ? String(seqRaw) : '';
  const insRaw = String(residue.ins_code ?? residue.insCode ?? '').trim();
  const ins = insRaw === '\0' ? '' : insRaw;
  const num = `${seqStr}${ins}`;

  const fmt = String(options.format || DEFAULT_RESIDUE_LABEL_CONFIG.format).trim();
  switch (fmt) {
    case 'upper3_num':
      return `${upper3}${num}`;
    case 'code1_num':
      return `${code1}${num}`;
    case 'chain_title3_num':
      return chain ? `${chain}:${title3}${num}` : `${title3}${num}`;
    case 'title3_num_chain':
      return chain ? `${title3}${num} (${chain})` : `${title3}${num}`;
    case 'title3_space_num':
      return `${title3} ${num}`.trim();
    case 'custom': {
      const tpl =
        typeof options.customTemplate === 'string' && options.customTemplate.trim().length > 0
          ? options.customTemplate
          : DEFAULT_RESIDUE_LABEL_CONFIG.customTemplate;
      const tokens = {
        '{Res}': title3,
        '{RES}': upper3,
        '{1}': code1,
        '{num}': num,
        '{chain}': chain,
      };
      return tpl.replace(/\{(?:Res|RES|1|num|chain)\}/g, (m) => tokens[m] ?? m);
    }
    case 'title3_num':
    default:
      return `${title3}${num}`;
  }
}

export function normalizeResidueLabelConfig(input = {}) {
  const raw = input && typeof input === 'object' ? input : {};
  const scope = RESIDUE_LABEL_SCOPES.includes(raw.scope) ? raw.scope : DEFAULT_RESIDUE_LABEL_CONFIG.scope;
  const validFormat = RESIDUE_LABEL_FORMATS.some((f) => f.id === raw.format)
    ? raw.format
    : DEFAULT_RESIDUE_LABEL_CONFIG.format;
  const customTemplate =
    typeof raw.customTemplate === 'string' && raw.customTemplate.trim().length > 0
      ? raw.customTemplate
      : DEFAULT_RESIDUE_LABEL_CONFIG.customTemplate;
  const style = RESIDUE_LABEL_STYLES.includes(raw.style)
    ? raw.style
    : DEFAULT_RESIDUE_LABEL_CONFIG.style;
  const fontSizeRaw = Number(raw.fontSize);
  const fontSize = Number.isFinite(fontSizeRaw)
    ? Math.min(20, Math.max(9, Math.round(fontSizeRaw)))
    : DEFAULT_RESIDUE_LABEL_CONFIG.fontSize;
  const color = normalizeHexColor(raw.color, DEFAULT_RESIDUE_LABEL_CONFIG.color);
  const showInStudio =
    raw.showInStudio !== undefined
      ? Boolean(raw.showInStudio)
      : DEFAULT_RESIDUE_LABEL_CONFIG.showInStudio;
  const pinnedKeys = Array.isArray(raw.pinnedKeys)
    ? Array.from(new Set(raw.pinnedKeys.map((k) => String(k || '').trim()).filter(Boolean)))
    : [];

  return {
    scope,
    format: validFormat,
    customTemplate,
    style,
    fontSize,
    color,
    showInStudio,
    pinnedKeys,
  };
}

/**
 * Resolves visible 3D residue label items from Rust `ComplexSequenceReport` & `InteractionContact[]`.
 *
 * @param {object | null} sequenceReport
 * @param {Array<object>} [interactions=[]]
 * @param {object} [config={}]
 * @param {object | Array<string> | Set<string> | null} [extra=null]
 * @returns {Array<{ key: string, text: string, chain: string, res_seq: number, res_name: string, code1: string, coords: [number, number, number], is_pocket: boolean, is_interacting: boolean }>}
 */
export function resolveResidueLabels(sequenceReport, interactions = [], config = {}, extra = null) {
  const cfg = normalizeResidueLabelConfig(config);
  if (!sequenceReport || !Array.isArray(sequenceReport.chains) || cfg.scope === 'off') {
    return [];
  }

  const interactingKeys = new Set();
  for (const row of interactions || []) {
    if (!row || row.chain == null || row.res_seq == null) continue;
    const ch = String(row.chain).trim();
    const seq = Number(row.res_seq);
    if (ch && Number.isFinite(seq)) {
      interactingKeys.add(`${ch}:${seq}`);
    }
  }

  const pinnedSet = new Set(cfg.pinnedKeys);
  const rawHidden =
    extra instanceof Set || Array.isArray(extra)
      ? [...extra]
      : (extra?.hiddenResidues ?? extra?.hiddenKeys ?? config?.hiddenKeys ?? config?.hiddenResidues);
  const hiddenSet = new Set(
    Array.isArray(rawHidden)
      ? rawHidden
          .map((k) => normalizeResidueKey(k) || String(k ?? '').trim())
          .filter(Boolean)
      : []
  );
  const seenKeys = new Set();
  const labels = [];

  for (const ch of sequenceReport.chains) {
    for (const res of ch?.residues || []) {
      const ca = res?.ca_coords;
      if (!ca || (!Array.isArray(ca) && !ArrayBuffer.isView(ca)) || ca.length < 3) {
        continue;
      }
      const x = Number(ca[0]);
      const y = Number(ca[1]);
      const z = Number(ca[2]);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        continue;
      }
      const chain = String(res.chain ?? ch.chain_id ?? 'A').trim() || 'A';
      const resSeq = Number(res.res_seq);
      if (!Number.isFinite(resSeq)) continue;

      const key = `${chain}:${resSeq}`;
      const normKey = normalizeResidueKey(key) || key;
      if (seenKeys.has(key) || hiddenSet.has(key) || hiddenSet.has(normKey)) continue;

      const isPocket = Boolean(res.is_pocket);
      const isInteracting = interactingKeys.has(key);
      const isPinned = pinnedSet.has(key);

      let include = false;
      if (cfg.scope === 'all') {
        include = true;
      } else if (cfg.scope === 'interacting') {
        include = isInteracting || isPinned;
      } else if (cfg.scope === 'pocket') {
        include = isPocket || isPinned;
      } else if (cfg.scope === 'pinned') {
        include = isPinned;
      }
      if (!include) continue;

      seenKeys.add(key);
      labels.push({
        key,
        text: formatResidueLabel(res, cfg),
        chain,
        res_seq: resSeq,
        res_name: String(res.res_name || '').trim(),
        code1: String(res.code1 || '').trim(),
        coords: [x, y, z],
        is_pocket: isPocket,
        is_interacting: isInteracting,
      });
    }
  }

  return labels;
}

function createComponentDefaults(overrides = {}) {
  const matId = MATERIAL_TEXTURE_DEFINITIONS[overrides.material]
    ? overrides.material
    : 'satin-studio';
  const def = MATERIAL_TEXTURE_DEFINITIONS[matId].defaults;
  return {
    visible: overrides.visible !== undefined ? Boolean(overrides.visible) : true,
    material: matId,
    colorMode: overrides.colorMode || 'uniform',
    color: normalizeHexColor(overrides.color, '#64748b'),
    roughness: clamp01(overrides.roughness, def.roughness),
    metalness: clamp01(overrides.metalness, def.metalness),
    opacity: clamp01(overrides.opacity, def.opacity ?? 1.0),
    textureScale: clampScale(overrides.textureScale, def.textureScale ?? 1.5),
  };
}

export function createDefaultSceneAppearance() {
  const defaultSss = SSS_SURFACE_PRESETS[0];
  return {
    presetId: 'active-scene',
    sssPresetId: defaultSss.id,
    background: 'white',
    backgroundHex: '#ffffff',
    lighting: defaultSss.lighting,
    ambientOcclusion: defaultSss.ambientOcclusion,
    castShadows: defaultSss.castShadows,
    shadowStrength: 0.5,
    lightRig: createDefaultLightRig(defaultSss.lighting),
    surfaceMode: 'ses',
    surfaceQuality: 'high',
    surfaceSmoothness: 6,
    surfaceProbeRadius: 1.4,
    surfaceCarve: 'none',
    cartoonQuality: 'high',
    cartoonSmoothness: 5,
    ligandStyle: 'ball-and-stick',
    crystalLigandStyle: 'sticks',
    ligandSurfaceMode: 'ses',
    ligandSurfaceColorMode: 'polarity',
    ligandSurfaceOpacity: 1.0,
    pocketRadius: 5.0,
    includeLabels: true,
    viewOptics: createDefaultViewOptics(),
    residueOverrides: createDefaultResidueOverrides(),
    components: {
      cartoon: createComponentDefaults({
        visible: true,
        material: 'satin-studio',
        colorMode: 'chain',
        color: '#0f766e',
      }),
      surface: {
        ...createComponentDefaults({
          visible: false,
          material: defaultSss.surface.material,
          colorMode: defaultSss.surface.colorMode,
          color: defaultSss.surface.color,
          roughness: defaultSss.surface.roughness,
          metalness: defaultSss.surface.metalness,
          opacity: defaultSss.surface.opacity,
        }),
        subPresetId: defaultSss.id,
        sssProfile: { ...defaultSss.surface.sssProfile },
      },
      pocket: createComponentDefaults({
        visible: true,
        material: 'satin-studio',
        colorMode: 'cpk',
        color: '#526074',
      }),
      ligand: createComponentDefaults({
        visible: true,
        material: 'glossy-enamel',
        colorMode: 'cpk',
        color: '#d97706',
      }),
      crystalLigand: createComponentDefaults({
        visible: true,
        material: 'satin-studio',
        colorMode: 'uniform',
        color: '#d97706',
      }),
      hbonds: createComponentDefaults({
        visible: true,
        material: 'satin-studio',
        colorMode: 'uniform',
        color: '#0e7490',
      }),
      metals: createComponentDefaults({
        visible: true,
        material: 'polished-metal',
        colorMode: 'cpk',
        color: '#94a3b8',
      }),
    },
  };
}

function resolveBackgroundOption(bgIdOrHex, fallbackBg = 'white', fallbackHex = '#ffffff') {
  const byId = STUDIO_BACKGROUND_OPTIONS.find((b) => b.id === bgIdOrHex);
  if (byId) {
    return { background: byId.id, backgroundHex: byId.hex };
  }
  const s = String(bgIdOrHex || '').trim();
  if (/^#?[0-9a-fA-F]{6}$/.test(s)) {
    const hex = normalizeHexColor(s, fallbackHex);
    const matching = STUDIO_BACKGROUND_OPTIONS.find((b) => b.hex === hex);
    return { background: matching ? matching.id : 'custom', backgroundHex: hex };
  }
  return { background: fallbackBg, backgroundHex: fallbackHex };
}

export function normalizeSceneAppearance(input = {}) {
  const def = createDefaultSceneAppearance();
  const raw = input && typeof input === 'object' ? input : {};
  const presetId = STUDIO_STYLE_PRESETS.some((p) => p.id === raw.presetId)
    ? raw.presetId
    : def.presetId;
  const sssPresetId = SSS_SURFACE_PRESETS.some((p) => p.id === raw.sssPresetId)
    ? raw.sssPresetId
    : def.sssPresetId;

  const bgResolved = resolveBackgroundOption(
    raw.backgroundHex ?? raw.background ?? def.background,
    def.background,
    def.backgroundHex
  );
  if (raw.background) {
    const matched = STUDIO_BACKGROUND_OPTIONS.find((b) => b.id === raw.background);
    if (matched) {
      bgResolved.background = matched.id;
      if (!raw.backgroundHex || STUDIO_BACKGROUND_OPTIONS.some((b) => b.hex === normalizeHexColor(raw.backgroundHex))) {
        bgResolved.backgroundHex = matched.hex;
      }
    }
  }

  const lighting = STUDIO_LIGHTING_OPTIONS.some((l) => l.id === raw.lighting)
    ? raw.lighting
    : def.lighting;
  const aoRaw = Number(raw.ambientOcclusion ?? raw.ambient_occlusion);
  const ambientOcclusion = Number.isFinite(aoRaw)
    ? Math.round(Math.min(1.0, Math.max(0.0, aoRaw)) * 100) / 100
    : def.ambientOcclusion;
  const castShadows =
    raw.castShadows !== undefined
      ? Boolean(raw.castShadows)
      : raw.cast_shadows !== undefined
        ? Boolean(raw.cast_shadows)
        : def.castShadows;
  const shadowStrengthRaw = Number(raw.shadowStrength ?? raw.shadow_strength);
  const shadowStrength = Number.isFinite(shadowStrengthRaw)
    ? Math.round(Math.min(1.0, Math.max(0.0, shadowStrengthRaw)) * 100) / 100
    : def.shadowStrength;
  const lightRig = normalizeLightRig(raw.lightRig ?? raw.light_rig, lighting);
  const surfaceMode = SURFACE_MODE_OPTIONS.some((m) => m.id === raw.surfaceMode)
    ? raw.surfaceMode
    : def.surfaceMode;
  const surfaceQuality = resolveSurfaceQualitySpec(raw.surfaceQuality ?? def.surfaceQuality).id;
  const smoothRaw = Number(raw.surfaceSmoothness);
  const surfaceSmoothness = Number.isFinite(smoothRaw)
    ? Math.max(0, Math.min(10, Math.round(smoothRaw)))
    : def.surfaceSmoothness;
  const probeRaw = Number(raw.surfaceProbeRadius);
  const surfaceProbeRadius = Number.isFinite(probeRaw)
    ? Math.round(Math.min(2.0, Math.max(0.8, probeRaw)) * 10) / 10
    : def.surfaceProbeRadius;
  const surfaceCarve = raw.surfaceCarve === 'preset' ? 'preset' : 'none';
  const cartoonQuality = resolveCartoonQualitySpec(
    raw.cartoonQuality ?? raw.cartoon_quality ?? def.cartoonQuality
  ).id;
  const cartoonSmoothRaw = Number(raw.cartoonSmoothness ?? raw.cartoon_smoothness);
  const cartoonSmoothness = Number.isFinite(cartoonSmoothRaw)
    ? Math.max(0, Math.min(10, Math.round(cartoonSmoothRaw)))
    : def.cartoonSmoothness;
  const rawLigStyle = String(raw.ligandStyle ?? def.ligandStyle).trim().toLowerCase();
  const ligandStyle = LIGAND_STYLE_OPTIONS.some((s) => s.id === rawLigStyle)
    ? rawLigStyle
    : def.ligandStyle;
  const rawCrystLigStyle = String(raw.crystalLigandStyle ?? def.crystalLigandStyle).trim().toLowerCase();
  const crystalLigandStyle = CRYSTAL_LIGAND_STYLE_OPTIONS.some((s) => s.id === rawCrystLigStyle)
    ? rawCrystLigStyle
    : def.crystalLigandStyle;
  const rawLigSurfMode = String(raw.ligandSurfaceMode ?? def.ligandSurfaceMode).trim().toLowerCase();
  const ligandSurfaceMode = LIGAND_SURFACE_MODE_OPTIONS.some((m) => m.id === rawLigSurfMode)
    ? rawLigSurfMode
    : def.ligandSurfaceMode;
  const rawLigSurfColor = String(raw.ligandSurfaceColorMode ?? def.ligandSurfaceColorMode).trim().toLowerCase();
  const ligandSurfaceColorMode = LIGAND_SURFACE_COLOR_OPTIONS.some((c) => c.id === rawLigSurfColor)
    ? rawLigSurfColor
    : def.ligandSurfaceColorMode;
  const ligSurfOpRaw = Number(raw.ligandSurfaceOpacity);
  const ligandSurfaceOpacity = Number.isFinite(ligSurfOpRaw)
    ? Math.round(Math.min(1.0, Math.max(0.10, ligSurfOpRaw)) * 100) / 100
    : def.ligandSurfaceOpacity;
  const radNum = Number(raw.pocketRadius);
  const pocketRadius = Number.isFinite(radNum) ? Math.min(12.0, Math.max(2.5, radNum)) : def.pocketRadius;
  const includeLabels =
    raw.includeLabels !== undefined ? Boolean(raw.includeLabels) : def.includeLabels;
  const viewOptics = normalizeViewOptics(raw.viewOptics ?? raw.view_optics ?? def.viewOptics);
  const residueOverrides = normalizeResidueOverrides(
    raw.residueOverrides ?? raw.residue_overrides ?? def.residueOverrides
  );

  const components = {};
  for (const cid of SCENE_COMPONENT_IDS) {
    const baseComp = def.components[cid];
    const inComp = raw.components?.[cid];
    if (!inComp || typeof inComp !== 'object') {
      components[cid] = { ...baseComp };
      continue;
    }
    const matId = MATERIAL_TEXTURE_DEFINITIONS[inComp.material] ? inComp.material : baseComp.material;
    const matDefs = MATERIAL_TEXTURE_DEFINITIONS[matId].defaults;
    const allowedModes = SCENE_COMPONENT_META[cid].allowColorModes;
    const colorMode = allowedModes.includes(inComp.colorMode) ? inComp.colorMode : baseComp.colorMode;
    const subList = getMaterialSubPresets(matId);
    const subPresetId =
      typeof inComp.subPresetId === 'string' && subList.some((p) => p.id === inComp.subPresetId)
        ? inComp.subPresetId
        : (inComp.material === baseComp.material && baseComp.subPresetId ? baseComp.subPresetId : null);
    const sssProfileNorm =
      inComp.sssProfile && typeof inComp.sssProfile === 'object'
        ? {
            ...inComp.sssProfile,
            ...(Number.isFinite(Number(inComp.sssProfile.ior))
              ? { ior: Math.round(Math.min(2.4, Math.max(1.0, Number(inComp.sssProfile.ior))) * 100) / 100 }
              : {}),
          }
        : null;
    const matProfileNorm =
      inComp.materialProfile && typeof inComp.materialProfile === 'object'
        ? {
            ...inComp.materialProfile,
            ...(Number.isFinite(Number(inComp.materialProfile.ior))
              ? { ior: Math.round(Math.min(2.4, Math.max(1.0, Number(inComp.materialProfile.ior))) * 100) / 100 }
              : {}),
            ...(Number.isFinite(Number(inComp.materialProfile.fresnelFalloff))
              ? { fresnelFalloff: Math.round(Math.min(1.0, Math.max(0.0, Number(inComp.materialProfile.fresnelFalloff))) * 100) / 100 }
              : {}),
            ...(Number.isFinite(Number(inComp.materialProfile.transmission))
              ? { transmission: Math.round(Math.min(1.0, Math.max(0.0, Number(inComp.materialProfile.transmission))) * 100) / 100 }
              : {}),
            ...(Number.isFinite(Number(inComp.materialProfile.thickness))
              ? { thickness: Math.round(Math.min(6.0, Math.max(0.0, Number(inComp.materialProfile.thickness))) * 100) / 100 }
              : {}),
            ...(Number.isFinite(Number(inComp.materialProfile.dispersion))
              ? { dispersion: Math.round(Math.min(3.0, Math.max(0.0, Number(inComp.materialProfile.dispersion))) * 100) / 100 }
              : {}),
          }
        : null;
    components[cid] = {
      visible: inComp.visible !== undefined ? Boolean(inComp.visible) : baseComp.visible,
      material: matId,
      colorMode,
      color: normalizeHexColor(inComp.color, baseComp.color),
      roughness: clamp01(inComp.roughness, matDefs.roughness ?? baseComp.roughness),
      metalness: clamp01(inComp.metalness, matDefs.metalness ?? baseComp.metalness),
      opacity: clamp01(inComp.opacity, matDefs.opacity ?? baseComp.opacity),
      textureScale: clampScale(inComp.textureScale, matDefs.textureScale ?? baseComp.textureScale),
      ...(subPresetId ? { subPresetId } : {}),
      ...(sssProfileNorm ? { sssProfile: sssProfileNorm } : {}),
      ...(matProfileNorm ? { materialProfile: matProfileNorm } : {}),
    };
  }

  return {
    presetId,
    sssPresetId,
    background: bgResolved.background,
    backgroundHex: bgResolved.backgroundHex,
    lighting,
    ambientOcclusion,
    castShadows,
    shadowStrength,
    lightRig,
    surfaceMode,
    surfaceQuality,
    surfaceSmoothness,
    surfaceProbeRadius,
    surfaceCarve,
    cartoonQuality,
    cartoonSmoothness,
    ligandStyle,
    crystalLigandStyle,
    ligandSurfaceMode,
    ligandSurfaceColorMode,
    ligandSurfaceOpacity,
    pocketRadius,
    includeLabels,
    viewOptics,
    residueOverrides,
    components,
  };
}

/**
 * Merges Tab 2 representation flags (supporting both `pocket` and legacy `pocketSticks`)
 * into a canonical `SceneAppearance` state.
 */
export function mergeRepresentationsIntoAppearance(appearance, reps = {}) {
  const next = normalizeSceneAppearance(appearance);
  if (!reps || typeof reps !== 'object') return next;
  if (typeof reps.cartoon === 'boolean') next.components.cartoon.visible = reps.cartoon;
  if (typeof reps.surface === 'boolean') next.components.surface.visible = reps.surface;
  if (typeof reps.pocket === 'boolean') next.components.pocket.visible = reps.pocket;
  else if (typeof reps.pocketSticks === 'boolean') next.components.pocket.visible = reps.pocketSticks;
  if (typeof reps.ligand === 'boolean') next.components.ligand.visible = reps.ligand;
  const nextCrystalVis =
    reps.crystalLigand ?? reps.crystal_ligand ?? reps.crystalOverlay ?? reps.crystal_overlay;
  if (typeof nextCrystalVis === 'boolean') {
    next.components.crystalLigand.visible = nextCrystalVis;
  }
  if (typeof reps.hbonds === 'boolean') next.components.hbonds.visible = reps.hbonds;
  if (typeof reps.metals === 'boolean') next.components.metals.visible = reps.metals;
  const nextLigStyle = reps.ligandStyle ?? reps.ligand_style;
  if (nextLigStyle !== undefined && nextLigStyle !== null) next.ligandStyle = nextLigStyle;
  const nextCrystalStyle = reps.crystalLigandStyle ?? reps.crystal_ligand_style;
  if (nextCrystalStyle !== undefined && nextCrystalStyle !== null) {
    next.crystalLigandStyle = nextCrystalStyle;
  }
  const nextLigSurfMode = reps.ligandSurfaceMode ?? reps.ligand_surface_mode;
  if (nextLigSurfMode !== undefined && nextLigSurfMode !== null) {
    next.ligandSurfaceMode = nextLigSurfMode;
  }
  const nextLigSurfColor = reps.ligandSurfaceColorMode ?? reps.ligand_surface_color_mode;
  if (nextLigSurfColor !== undefined && nextLigSurfColor !== null) {
    next.ligandSurfaceColorMode = nextLigSurfColor;
  }
  const nextLigSurfOp = reps.ligandSurfaceOpacity ?? reps.ligand_surface_opacity;
  if (nextLigSurfOp !== undefined && nextLigSurfOp !== null) {
    next.ligandSurfaceOpacity = nextLigSurfOp;
  }

  const applyCompPatch = (cid, patch) => {
    if (!patch || typeof patch !== 'object' || !next.components[cid]) return;
    const prev = next.components[cid];
    const target = { ...prev, ...patch };
    if (
      patch.material &&
      MATERIAL_TEXTURE_DEFINITIONS[patch.material] &&
      patch.material !== prev.material
    ) {
      const defs = MATERIAL_TEXTURE_DEFINITIONS[patch.material].defaults;
      if (patch.roughness === undefined && defs.roughness !== undefined) {
        target.roughness = defs.roughness;
      }
      if (patch.metalness === undefined && defs.metalness !== undefined) {
        target.metalness = defs.metalness;
      }
      if (patch.opacity === undefined && defs.opacity !== undefined) {
        target.opacity = defs.opacity;
      }
      if (patch.textureScale === undefined && defs.textureScale !== undefined) {
        target.textureScale = defs.textureScale;
      }
    }
    next.components[cid] = target;
  };

  if (reps.components && typeof reps.components === 'object') {
    for (const cid of SCENE_COMPONENT_IDS) {
      if (reps.components[cid] && typeof reps.components[cid] === 'object') {
        applyCompPatch(cid, reps.components[cid]);
      }
    }
  }

  const ligPatch = {};
  const ligCol = reps.ligandColor ?? reps.ligand_color;
  if (ligCol !== undefined && ligCol !== null) ligPatch.color = ligCol;
  const ligColMode = reps.ligandColorMode ?? reps.ligand_color_mode;
  if (ligColMode !== undefined && ligColMode !== null) ligPatch.colorMode = ligColMode;
  const ligMat = reps.ligandMaterial ?? reps.ligand_material;
  if (ligMat !== undefined && ligMat !== null) ligPatch.material = ligMat;
  if (Object.keys(ligPatch).length > 0) applyCompPatch('ligand', ligPatch);

  const crysPatch = {};
  const crysCol = reps.crystalLigandColor ?? reps.crystal_ligand_color;
  if (crysCol !== undefined && crysCol !== null) crysPatch.color = crysCol;
  const crysColMode = reps.crystalLigandColorMode ?? reps.crystal_ligand_color_mode;
  if (crysColMode !== undefined && crysColMode !== null) crysPatch.colorMode = crysColMode;
  const crysMat = reps.crystalLigandMaterial ?? reps.crystal_ligand_material;
  if (crysMat !== undefined && crysMat !== null) crysPatch.material = crysMat;
  if (Object.keys(crysPatch).length > 0) applyCompPatch('crystalLigand', crysPatch);

  const opticsPatch = { ...(reps.viewOptics ?? reps.view_optics ?? {}) };
  const flatOpticKeys = [
    'projection',
    'fovDeg',
    'fov_deg',
    'orthoScale',
    'ortho_scale',
    'slabEnabled',
    'slab_enabled',
    'slabNearOffset',
    'slab_near_offset',
    'slabFarOffset',
    'slab_far_offset',
    'slabLockThickness',
    'slab_lock_thickness',
    'sliceMode',
    'slice_mode',
    'sliceOffset',
    'slice_offset',
    'sliceThickness',
    'slice_thickness',
    'sliceInvert',
    'slice_invert',
    'sliceAffectAtoms',
    'slice_affect_atoms',
    'fogEnabled',
    'fog_enabled',
    'fogFrontIntensity',
    'fog_front_intensity',
    'fogBackIntensity',
    'fog_back_intensity',
    'fogClearHalfWidth',
    'fog_clear_half_width',
    'focusOffset',
    'focus_offset',
    'dofEnabled',
    'dof_enabled',
    'dofFStop',
    'dof_fstop',
  ];
  for (const k of flatOpticKeys) {
    if (reps[k] !== undefined) opticsPatch[k] = reps[k];
  }
  if (Object.keys(opticsPatch).length > 0) {
    next.viewOptics = normalizeViewOptics({ ...next.viewOptics, ...opticsPatch });
  }
  const overridesPatch = reps.residueOverrides ?? reps.residue_overrides;
  if (overridesPatch && typeof overridesPatch === 'object') {
    next.residueOverrides = normalizeResidueOverrides({
      ...next.residueOverrides,
      ...overridesPatch,
    });
  }

  return normalizeSceneAppearance(next);
}

export function extractRepresentationsFromAppearance(appearance) {
  const norm = normalizeSceneAppearance(appearance);
  const c = norm.components;
  return {
    cartoon: c.cartoon.visible,
    surface: c.surface.visible,
    pocket: c.pocket.visible,
    pocketSticks: c.pocket.visible,
    ligand: c.ligand.visible,
    crystalLigand: c.crystalLigand.visible,
    hbonds: c.hbonds.visible,
    metals: c.metals.visible,
  };
}

const DEFAULT_SSS_RECIPE = SSS_SURFACE_PRESETS[0];

const PRESET_RECIPES = {
  'active-scene': {
    background: 'white',
    lighting: DEFAULT_SSS_RECIPE.lighting,
    ambientOcclusion: DEFAULT_SSS_RECIPE.ambientOcclusion,
    castShadows: DEFAULT_SSS_RECIPE.castShadows,
    sssPresetId: DEFAULT_SSS_RECIPE.id,
    surfaceCarve: 'none',
    visibility: null,
    components: createDefaultSceneAppearance().components,
  },
  'clay-matte-surface': {
    background: 'white',
    lighting: DEFAULT_SSS_RECIPE.lighting,
    ambientOcclusion: DEFAULT_SSS_RECIPE.ambientOcclusion,
    castShadows: DEFAULT_SSS_RECIPE.castShadows,
    sssPresetId: DEFAULT_SSS_RECIPE.id,
    surfaceCarve: 'none',
    visibility: { cartoon: false, surface: true, pocket: true, ligand: true, crystalLigand: true, hbonds: true, metals: true },
    components: {
      cartoon: { material: 'matte-clay', colorMode: 'chain', color: '#4e8aa6', opacity: 1.0 },
      surface: {
        ...DEFAULT_SSS_RECIPE.surface,
        sssProfile: { ...DEFAULT_SSS_RECIPE.surface.sssProfile },
      },
      pocket: { material: 'satin-studio', colorMode: 'cpk', color: '#475569', opacity: 1.0 },
      ligand: { material: 'glossy-enamel', colorMode: 'cpk', color: '#0ea5e9', opacity: 1.0 },
      crystalLigand: { material: 'satin-studio', colorMode: 'uniform', color: '#d97706', opacity: 1.0 },
      hbonds: { material: 'satin-studio', colorMode: 'uniform', color: '#0b63ce', opacity: 1.0 },
      metals: { material: 'polished-metal', colorMode: 'cpk', color: '#64748b', opacity: 1.0 },
    },
  },
  'pocket-publication': {
    background: 'white',
    lighting: 'light-lab',
    surfaceCarve: 'none',
    visibility: { cartoon: false, surface: false, pocket: true, ligand: true, crystalLigand: true, hbonds: true, metals: true },
    components: {
      cartoon: { material: 'satin-studio', colorMode: 'chain', color: '#4e8aa6', opacity: 1.0 },
      surface: { material: 'frosted-glass', colorMode: 'uniform', color: '#eef3f8', opacity: 0.24 },
      pocket: { material: 'satin-studio', colorMode: 'cpk', color: '#4d5d73', opacity: 1.0 },
      ligand: { material: 'glossy-enamel', colorMode: 'cpk', color: '#d97706', opacity: 1.0 },
      crystalLigand: { material: 'satin-studio', colorMode: 'uniform', color: '#d97706', opacity: 1.0 },
      hbonds: { material: 'satin-studio', colorMode: 'uniform', color: '#0e7490', opacity: 1.0 },
      metals: { material: 'polished-metal', colorMode: 'cpk', color: '#64748b', opacity: 1.0 },
    },
  },
  'chimerax-porcelain': {
    background: 'light-studio',
    lighting: 'light-lab',
    surfaceCarve: 'preset',
    visibility: { cartoon: true, surface: true, pocket: true, ligand: true, crystalLigand: true, hbonds: true, metals: true },
    components: {
      cartoon: { material: 'porcelain', colorMode: 'chain', color: '#4e8aa6', opacity: 1.0 },
      surface: { material: 'frosted-glass', colorMode: 'uniform', color: '#eef3f8', opacity: 0.24 },
      pocket: { material: 'satin-studio', colorMode: 'cpk', color: '#b4c2d0', opacity: 1.0 },
      ligand: { material: 'glossy-enamel', colorMode: 'cpk', color: '#0ea56c', opacity: 1.0 },
      crystalLigand: { material: 'porcelain', colorMode: 'uniform', color: '#d97706', opacity: 1.0 },
      hbonds: { material: 'satin-studio', colorMode: 'uniform', color: '#0284c7', opacity: 1.0 },
      metals: { material: 'polished-metal', colorMode: 'cpk', color: '#64748b', opacity: 1.0 },
    },
  },
  'waxy-sss': {
    background: 'slate-dark',
    lighting: 'warm-studio',
    surfaceCarve: 'preset',
    visibility: { cartoon: true, surface: true, pocket: true, ligand: true, crystalLigand: true, hbonds: true, metals: true },
    components: {
      cartoon: { material: 'porcelain', colorMode: 'uniform', color: '#dde6f0', opacity: 1.0 },
      surface: { material: 'organic-sss', colorMode: 'uniform', color: '#d64530', opacity: 1.0 },
      pocket: { material: 'satin-studio', colorMode: 'cpk', color: '#d8e0ea', opacity: 1.0 },
      ligand: { material: 'polished-metal', colorMode: 'cpk', color: '#e2ad44', opacity: 1.0 },
      crystalLigand: { material: 'satin-studio', colorMode: 'uniform', color: '#cbd5e1', opacity: 1.0 },
      hbonds: { material: 'emissive-glow', colorMode: 'uniform', color: '#38bdf8', opacity: 1.0 },
      metals: { material: 'polished-metal', colorMode: 'cpk', color: '#e2ad44', opacity: 1.0 },
    },
  },
  'frosted-glass': {
    background: 'obsidian',
    lighting: 'dark-jewel',
    surfaceCarve: 'preset',
    visibility: { cartoon: true, surface: true, pocket: true, ligand: true, crystalLigand: true, hbonds: true, metals: true },
    components: {
      cartoon: { material: 'polished-metal', colorMode: 'uniform', color: '#cbd5e1', opacity: 1.0 },
      surface: { material: 'frosted-glass', colorMode: 'uniform', color: '#7dd3fc', opacity: 0.35 },
      pocket: { material: 'brushed-metal', colorMode: 'cpk', color: '#b8c5d6', opacity: 1.0 },
      ligand: { material: 'polished-metal', colorMode: 'cpk', color: '#f2b086', opacity: 1.0 },
      crystalLigand: { material: 'brushed-metal', colorMode: 'uniform', color: '#94a3b8', opacity: 1.0 },
      hbonds: { material: 'emissive-glow', colorMode: 'uniform', color: '#38bdf8', opacity: 1.0 },
      metals: { material: 'polished-metal', colorMode: 'cpk', color: '#cbd5e1', opacity: 1.0 },
    },
  },
  'jade-sss': {
    background: 'light-studio',
    lighting: 'light-lab',
    surfaceCarve: 'preset',
    visibility: { cartoon: true, surface: true, pocket: true, ligand: true, crystalLigand: true, hbonds: true, metals: true },
    components: {
      cartoon: { material: 'brushed-metal', colorMode: 'uniform', color: '#8fa1b5', opacity: 1.0 },
      surface: { material: 'organic-sss', colorMode: 'uniform', color: '#056b49', opacity: 1.0 },
      pocket: { material: 'satin-studio', colorMode: 'cpk', color: '#b6c4d4', opacity: 1.0 },
      ligand: { material: 'polished-metal', colorMode: 'cpk', color: '#d07742', opacity: 1.0 },
      crystalLigand: { material: 'satin-studio', colorMode: 'uniform', color: '#94a3b8', opacity: 1.0 },
      hbonds: { material: 'emissive-glow', colorMode: 'uniform', color: '#0284c7', opacity: 1.0 },
      metals: { material: 'polished-metal', colorMode: 'cpk', color: '#d07742', opacity: 1.0 },
    },
  },
  'gold-obsidian': {
    background: 'obsidian',
    lighting: 'dark-jewel',
    surfaceCarve: 'preset',
    visibility: { cartoon: true, surface: true, pocket: true, ligand: true, crystalLigand: true, hbonds: true, metals: true },
    components: {
      cartoon: { material: 'polished-metal', colorMode: 'uniform', color: '#e5b454', opacity: 1.0 },
      surface: { material: 'brushed-metal', colorMode: 'uniform', color: '#2c3340', opacity: 1.0 },
      pocket: { material: 'polished-metal', colorMode: 'cpk', color: '#e6c47e', opacity: 1.0 },
      ligand: { material: 'frosted-glass', colorMode: 'cpk', color: '#f43f5e', opacity: 0.96 },
      crystalLigand: { material: 'polished-metal', colorMode: 'uniform', color: '#e5b454', opacity: 1.0 },
      hbonds: { material: 'emissive-glow', colorMode: 'uniform', color: '#fbbf24', opacity: 1.0 },
      metals: { material: 'polished-metal', colorMode: 'cpk', color: '#fde047', opacity: 1.0 },
    },
  },
};

/**
 * Applies a curated style preset onto an existing `SceneAppearance` without clobbering
 * the user's component visibility flags unless `applyVisibility` is explicitly `true`,
 * and preserving the user's top-level `lighting` / `castShadows` unless `preserveLighting` is `false`.
 *
 * @param {object} current
 * @param {string} presetId
 * @param {{ applyVisibility?: boolean, activeSceneSnapshot?: object | null, preserveLighting?: boolean }} [options]
 */
export function applyStylePresetToAppearance(
  current,
  presetId,
  { applyVisibility = false, activeSceneSnapshot = null, preserveLighting = true } = {}
) {
  const base = normalizeSceneAppearance(current);
  const resolvedPresetId = PRESET_RECIPES[presetId] ? presetId : 'active-scene';

  if (resolvedPresetId === 'active-scene') {
    if (base.presetId === 'active-scene') {
      return normalizeSceneAppearance({
        ...base,
        presetId: 'active-scene',
        surfaceCarve: 'none',
      });
    }
    if (activeSceneSnapshot && typeof activeSceneSnapshot === 'object') {
      const snap = normalizeSceneAppearance(activeSceneSnapshot);
      const nextComponents = {};
      for (const cid of SCENE_COMPONENT_IDS) {
        const prevComp = base.components[cid];
        const snapComp = snap.components[cid];
        nextComponents[cid] = {
          ...snapComp,
          visible: applyVisibility ? snapComp.visible : prevComp.visible,
        };
      }
      return normalizeSceneAppearance({
        ...base,
        presetId: 'active-scene',
        sssPresetId: snap.sssPresetId,
        background: snap.background,
        backgroundHex: snap.backgroundHex,
        lighting: preserveLighting ? base.lighting : snap.lighting,
        ambientOcclusion: snap.ambientOcclusion,
        castShadows: preserveLighting ? base.castShadows : snap.castShadows,
        shadowStrength: preserveLighting ? base.shadowStrength : snap.shadowStrength,
        lightRig: preserveLighting ? base.lightRig : snap.lightRig,
        surfaceCarve: 'none',
        components: nextComponents,
      });
    }
  }

  const recipe = PRESET_RECIPES[resolvedPresetId];
  const bgOpt = STUDIO_BACKGROUND_OPTIONS.find((b) => b.id === recipe.background) || STUDIO_BACKGROUND_OPTIONS[0];

  const nextComponents = {};
  for (const cid of SCENE_COMPONENT_IDS) {
    const prevComp = base.components[cid];
    const spec = recipe.components[cid];
    const matId = MATERIAL_TEXTURE_DEFINITIONS[spec.material] ? spec.material : prevComp.material;
    const matDefs = MATERIAL_TEXTURE_DEFINITIONS[matId].defaults;
    const vis = applyVisibility && recipe.visibility && typeof recipe.visibility[cid] === 'boolean'
      ? recipe.visibility[cid]
      : prevComp.visible;

    nextComponents[cid] = {
      visible: vis,
      material: matId,
      colorMode: spec.colorMode || prevComp.colorMode,
      color: normalizeHexColor(spec.color, prevComp.color),
      roughness: clamp01(spec.roughness, matDefs.roughness ?? prevComp.roughness),
      metalness: clamp01(spec.metalness, matDefs.metalness ?? prevComp.metalness),
      opacity: clamp01(spec.opacity, matDefs.opacity ?? 1.0),
      textureScale: clampScale(spec.textureScale, matDefs.textureScale ?? 1.5),
      ...(spec.sssProfile && typeof spec.sssProfile === 'object'
        ? { sssProfile: { ...spec.sssProfile } }
        : {}),
    };
  }

  return normalizeSceneAppearance({
    ...base,
    presetId: resolvedPresetId,
    sssPresetId: recipe.sssPresetId ?? base.sssPresetId,
    background: bgOpt.id,
    backgroundHex: bgOpt.hex,
    lighting: preserveLighting ? base.lighting : recipe.lighting,
    ambientOcclusion: recipe.ambientOcclusion ?? base.ambientOcclusion,
    castShadows: preserveLighting ? base.castShadows : (recipe.castShadows ?? base.castShadows),
    shadowStrength: preserveLighting ? base.shadowStrength : (recipe.shadowStrength ?? base.shadowStrength),
    lightRig: preserveLighting ? base.lightRig : createDefaultLightRig(recipe.lighting),
    surfaceCarve: recipe.surfaceCarve,
    components: nextComponents,
  });
}

/**
 * Applies one of the 10 curated `SSS_SURFACE_PRESETS` (Porcelain, Hydrogel, Beeswax, Alabaster,
 * Pearl, Glacier, Celadon Jade, Rose Quartz) directly to the molecular surface while keeping
 * the user's current top-level `lighting`, `background`, and `castShadows` intact by default.
 */
export function applySssSurfacePresetToAppearance(
  appearance,
  sssPresetId,
  { applyVisibility = true, preserveLighting = true } = {}
) {
  const base = normalizeSceneAppearance(appearance);
  const preset = resolveSssSurfacePreset(sssPresetId);
  return normalizeSceneAppearance({
    ...base,
    presetId: 'clay-matte-surface',
    sssPresetId: preset.id,
    background: preserveLighting ? base.background : 'white',
    backgroundHex: preserveLighting ? base.backgroundHex : '#ffffff',
    lighting: preserveLighting ? base.lighting : preset.lighting,
    castShadows: preserveLighting ? base.castShadows : preset.castShadows,
    shadowStrength: preserveLighting ? base.shadowStrength : base.shadowStrength,
    lightRig: preserveLighting ? base.lightRig : createDefaultLightRig(preset.lighting),
    ambientOcclusion: preset.ambientOcclusion,
    surfaceCarve: 'none',
    components: {
      ...base.components,
      cartoon: {
        ...base.components.cartoon,
        visible: applyVisibility ? false : base.components.cartoon.visible,
      },
      surface: {
        ...base.components.surface,
        visible: applyVisibility ? true : base.components.surface.visible,
        material: preset.surface.material,
        subPresetId: preset.id,
        colorMode: preset.surface.colorMode,
        color: preset.surface.color,
        roughness: preset.surface.roughness,
        metalness: preset.surface.metalness,
        opacity: preset.surface.opacity,
        sssProfile: { ...preset.surface.sssProfile },
      },
      pocket: {
        ...base.components.pocket,
        visible: applyVisibility ? true : base.components.pocket.visible,
      },
      ligand: {
        ...base.components.ligand,
        visible: applyVisibility ? true : base.components.ligand.visible,
      },
      hbonds: {
        ...base.components.hbonds,
        visible: applyVisibility ? true : base.components.hbonds.visible,
      },
    },
  });
}

/**
 * Applies a real-world contextual sub-preset for a component's currently selected material
 * without altering top-level `lighting`, `background`, `castShadows`, or visibility.
 */
export function applyMaterialSubPresetToComponent(
  appearance,
  componentId,
  subPresetId,
  { applyColor = true } = {}
) {
  const base = normalizeSceneAppearance(appearance);
  if (!SCENE_COMPONENT_IDS.includes(componentId)) {
    return base;
  }
  const prevComp = base.components[componentId];
  const matId = prevComp.material;
  const preset = resolveMaterialSubPreset(matId, subPresetId);
  if (!preset) return base;

  let nextComp;
  let nextSssPresetId = base.sssPresetId;
  let nextAo = base.ambientOcclusion;

  if (matId === 'organic-sss' && preset.surface) {
    nextComp = {
      ...prevComp,
      subPresetId: preset.id,
      color: applyColor ? preset.surface.color : prevComp.color,
      roughness: preset.surface.roughness,
      metalness: preset.surface.metalness,
      opacity: preset.surface.opacity,
      sssProfile: { ...preset.surface.sssProfile },
    };
    delete nextComp.materialProfile;
    if (componentId === 'surface') {
      nextSssPresetId = preset.id;
      if (Number.isFinite(Number(preset.ambientOcclusion))) {
        nextAo = Number(preset.ambientOcclusion);
      }
    }
  } else {
    nextComp = {
      ...prevComp,
      subPresetId: preset.id,
      color: applyColor ? preset.color : prevComp.color,
      roughness: preset.roughness,
      metalness: preset.metalness,
      opacity: preset.opacity,
      textureScale: preset.textureScale,
      ...(preset.materialProfile && typeof preset.materialProfile === 'object'
        ? { materialProfile: { ...preset.materialProfile } }
        : {}),
    };
    delete nextComp.sssProfile;
  }

  return normalizeSceneAppearance({
    ...base,
    sssPresetId: nextSssPresetId,
    ambientOcclusion: nextAo,
    components: {
      ...base.components,
      [componentId]: nextComp,
    },
  });
}

function readFiniteVec3(vec) {
  if (!Array.isArray(vec) || vec.length < 3) return null;
  const x = vec[0];
  const y = vec[1];
  const z = vec[2];
  if (
    typeof x !== 'number' ||
    typeof y !== 'number' ||
    typeof z !== 'number' ||
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    !Number.isFinite(z)
  ) {
    return null;
  }
  return [x, y, z];
}

/**
 * Validates and normalizes a persisted `.kiteproj` bookmark camera snapshot.
 *
 * @param {object | null | undefined} cam
 * @returns {object | null}
 */
export function normalizeBookmarkCameraSnapshot(cam) {
  if (!cam || typeof cam !== 'object' || Array.isArray(cam)) return null;
  const position = readFiniteVec3(cam.position);
  const target = readFiniteVec3(cam.target);
  if (!position || !target) return null;

  const rawUp = readFiniteVec3(cam.up);
  let up = [0, 1, 0];
  if (rawUp) {
    const len = Math.hypot(rawUp[0], rawUp[1], rawUp[2]);
    if (len > 1e-8) {
      up = [rawUp[0] / len, rawUp[1] / len, rawUp[2] / len];
    }
  }

  const rawProj = String(cam.projection || 'perspective').trim().toLowerCase();
  const out = {
    position,
    target,
    up,
    projection: rawProj === 'orthographic' || rawProj === 'ortho' ? 'orthographic' : 'perspective',
  };

  const rawFov = cam.fovDeg ?? cam.fov_deg;
  if (typeof rawFov === 'number' && Number.isFinite(rawFov)) {
    out.fovDeg = Math.min(120, Math.max(5, rawFov));
  }

  const rawOrtho = cam.orthoScale ?? cam.ortho_scale;
  if (typeof rawOrtho === 'number' && Number.isFinite(rawOrtho)) {
    out.orthoScale = Math.min(300, Math.max(4, rawOrtho));
  }

  return out;
}

/**
 * Resolves the effective `SceneAppearance` from a `.kiteproj` `ProjectViewBookmark`,
 * supporting both v1+ full `scene_appearance` bookmarks and legacy preset-only bookmarks.
 *
 * @param {object} baseAppearance
 * @param {object | null | undefined} bookmark
 * @param {{ activeSceneSnapshot?: object | null }} [options]
 * @returns {object}
 */
export function resolveSceneAppearanceFromBookmark(
  baseAppearance,
  bookmark,
  { activeSceneSnapshot = null } = {}
) {
  let next = normalizeSceneAppearance(baseAppearance);
  if (!bookmark || typeof bookmark !== 'object' || Array.isArray(bookmark)) {
    return next;
  }

  const rawSceneApp = bookmark.scene_appearance ?? bookmark.sceneAppearance;
  const rawPreset = bookmark.studio_preset ?? bookmark.studioPreset;
  const rawPresetStr = typeof rawPreset === 'string' ? rawPreset.trim() : '';

  if (rawSceneApp && typeof rawSceneApp === 'object' && !Array.isArray(rawSceneApp)) {
    next = normalizeSceneAppearance(rawSceneApp);
  } else if (rawPresetStr) {
    const presetId = PRESET_RECIPES[rawPresetStr] ? rawPresetStr : 'active-scene';
    next = applyStylePresetToAppearance(next, presetId, {
      applyVisibility: presetId !== 'active-scene',
      activeSceneSnapshot,
      preserveLighting: false,
    });
  }

  if (rawPresetStr && PRESET_RECIPES[rawPresetStr]) {
    next.presetId = rawPresetStr;
  }

  const rawVo = bookmark.view_optics ?? bookmark.viewOptics;
  if (rawVo && typeof rawVo === 'object' && !Array.isArray(rawVo)) {
    next.viewOptics = normalizeViewOptics(rawVo);
  }

  const rawRo = bookmark.residue_overrides ?? bookmark.residueOverrides;
  if (rawRo && typeof rawRo === 'object' && !Array.isArray(rawRo)) {
    next.residueOverrides = normalizeResidueOverrides(rawRo);
  }

  return normalizeSceneAppearance(next);
}
