import * as THREE from 'three/webgpu';
import {
  MATERIAL_TEXTURE_DEFINITIONS,
  STUDIO_BACKGROUND_OPTIONS,
  normalizeSceneAppearance,
  sampleLigandPolarityRgb,
  sphericalToStudioPos,
} from '@kite-studio/scene';

export const STUDIO_CPK_COLORS = Object.freeze({
  C: 0x3b4452,
  N: 0x2563eb,
  O: 0xdc2626,
  S: 0xeab308,
  P: 0xea580c,
  F: 0x16a34a,
  CL: 0x0d9488,
  BR: 0x991b1b,
  I: 0x7e22ce,
  H: 0xe2e8f0,
  ZN: 0x64748b,
  MG: 0x22c55e,
  FE: 0xd97706,
  CA: 0x94a3b8,
  CU: 0xc2410c,
  MN: 0x9333ea,
});

export const STUDIO_CHAIN_PALETTE = Object.freeze([
  0x0f766e,
  0xc28e5c,
  0x2563eb,
  0x65a30d,
  0x7c3aed,
  0xdb2777,
]);

const PROCEDURAL_TEXTURE_CACHE = new Map();

function hash2D(ix, iy, seed = 1337) {
  let h = (ix * 374761393 + iy * 668265263 + seed * 1442695041) | 0;
  h = ((h ^ (h >>> 13)) * 1274126177) | 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

function periodicNoise(x, y, period, seed) {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = x - xi;
  const yf = y - yi;
  const u = xf * xf * (3 - 2 * xf);
  const v = yf * yf * (3 - 2 * yf);
  const x0 = ((xi % period) + period) % period;
  const y0 = ((yi % period) + period) % period;
  const x1 = (x0 + 1) % period;
  const y1 = (y0 + 1) % period;

  const n00 = hash2D(x0, y0, seed);
  const n10 = hash2D(x1, y0, seed);
  const n01 = hash2D(x0, y1, seed);
  const n11 = hash2D(x1, y1, seed);
  const nx0 = n00 * (1 - u) + n10 * u;
  const nx1 = n01 * (1 - u) + n11 * u;
  return nx0 * (1 - v) + nx1 * v;
}

function sampleHeightField(kind, u, v) {
  const twoPi = Math.PI * 2;
  if (kind === 'brushed') {
    const streak =
      0.55 * periodicNoise(u * 4, v * 48, 48, 101) +
      0.30 * periodicNoise(u * 8, v * 96, 96, 202) +
      0.15 * Math.sin(v * 24 * twoPi);
    return Math.min(1, Math.max(0, streak));
  }
  if (kind === 'weave') {
    const warp = Math.sin(u * 16 * twoPi) * Math.cos(v * 8 * twoPi);
    const weft = Math.cos(u * 8 * twoPi) * Math.sin(v * 16 * twoPi);
    const micro = periodicNoise(u * 32, v * 32, 32, 303);
    return Math.min(1, Math.max(0, 0.5 + 0.25 * (warp + weft) + 0.12 * (micro - 0.5)));
  }
  if (kind === 'frosted') {
    const f1 = periodicNoise(u * 24, v * 24, 24, 404);
    const f2 = periodicNoise(u * 48, v * 48, 48, 505);
    return Math.min(1, Math.max(0, 0.55 * f1 + 0.45 * f2));
  }
  // 'grain' (matte clay / micro-grain stone)
  const g1 = periodicNoise(u * 16, v * 16, 16, 606);
  const g2 = periodicNoise(u * 32, v * 32, 32, 707);
  const g3 = periodicNoise(u * 64, v * 64, 64, 808);
  return Math.min(1, Math.max(0, 0.50 * g1 + 0.32 * g2 + 0.18 * g3));
}

function configureProceduralTexture(tex, scale) {
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.repeat.set(scale, scale);
  tex.updateMatrix();
  tex.needsUpdate = true;
  return tex;
}

/**
 * Generates and caches tileable 128x128 normal & roughness DataTextures for procedural materials.
 * Cached textures are shared across material instances and never disposed when materials rebuild.
 *
 * @param {'grain' | 'brushed' | 'weave' | 'frosted' | null} textureKind
 * @param {number} [scale=1.5]
 * @returns {{ normalMap: THREE.DataTexture, roughnessMap: THREE.DataTexture } | null}
 */
export function getProceduralTexturePair(textureKind, scale = 1.5) {
  if (!textureKind) return null;
  const qScale = Math.round(Math.min(12, Math.max(0.25, Number(scale) || 1.5)) * 4) / 4;
  const cacheKey = `${textureKind}@${qScale}`;
  if (PROCEDURAL_TEXTURE_CACHE.has(cacheKey)) {
    return PROCEDURAL_TEXTURE_CACHE.get(cacheKey);
  }

  const size = 128;
  const normalData = new Uint8Array(size * size * 4);
  const roughData = new Uint8Array(size * size * 4);
  const heights = new Float32Array(size * size);

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      heights[y * size + x] = sampleHeightField(textureKind, x / size, y / size);
    }
  }

  const strength =
    textureKind === 'brushed'
      ? 2.2
      : textureKind === 'weave'
        ? 2.4
        : textureKind === 'frosted'
          ? 1.5
          : 2.0;

  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const idx = y * size + x;
      const hL = heights[y * size + xm];
      const hR = heights[y * size + xp];
      const hD = heights[ym * size + x];
      const hU = heights[yp * size + x];

      const dx = (hL - hR) * strength;
      const dy = (hD - hU) * strength;
      const dz = 1.0;
      const invLen = 1.0 / Math.hypot(dx, dy, dz);

      const off = idx * 4;
      normalData[off] = Math.round((dx * invLen * 0.5 + 0.5) * 255);
      normalData[off + 1] = Math.round((dy * invLen * 0.5 + 0.5) * 255);
      normalData[off + 2] = Math.round((dz * invLen * 0.5 + 0.5) * 255);
      normalData[off + 3] = 255;

      const roughByte = Math.round((0.72 + 0.28 * heights[idx]) * 255);
      roughData[off] = roughByte;
      roughData[off + 1] = roughByte;
      roughData[off + 2] = roughByte;
      roughData[off + 3] = 255;
    }
  }

  const normalMap = configureProceduralTexture(
    new THREE.DataTexture(normalData, size, size, THREE.RGBAFormat, THREE.UnsignedByteType),
    qScale
  );
  const roughnessMap = configureProceduralTexture(
    new THREE.DataTexture(roughData, size, size, THREE.RGBAFormat, THREE.UnsignedByteType),
    qScale
  );

  const pair = { normalMap, roughnessMap };
  PROCEDURAL_TEXTURE_CACHE.set(cacheKey, pair);
  return pair;
}

let cachedSasaRampTexture = null;
let cachedLigandPolarityRampTexture = null;

function getSasaExposureRampTexture() {
  if (cachedSasaRampTexture) return cachedSasaRampTexture;
  const width = 256;
  const data = new Uint8Array(width * 4);
  const lerpCh = (a, b, t) => Math.round(a + (b - a) * t);
  for (let i = 0; i < width; i++) {
    const t = i / (width - 1);
    let r;
    let g;
    let b;
    if (t < 0.45) {
      const k = t / 0.45;
      r = lerpCh(15, 226, k);
      g = lerpCh(118, 232, k);
      b = lerpCh(110, 240, k);
    } else {
      const k = (t - 0.45) / 0.55;
      r = lerpCh(226, 217, k);
      g = lerpCh(232, 119, k);
      b = lerpCh(240, 6, k);
    }
    const off = i * 4;
    data[off] = r;
    data[off + 1] = g;
    data[off + 2] = b;
    data[off + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, width, 1, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  cachedSasaRampTexture = tex;
  return tex;
}

/**
 * 256x1 diverging polarity ramp for pure-Rust `SurfaceScope::Ligand` vertex scalar `[0, 1]`:
 * `0.0` Acceptor Oxygen (#dc2626) -> `0.5` Neutral Carbon (#dde4ee) -> `1.0` Donor Nitrogen (#2563eb).
 */
export function getLigandPolarityRampTexture() {
  if (cachedLigandPolarityRampTexture) return cachedLigandPolarityRampTexture;
  const width = 256;
  const data = new Uint8Array(width * 4);
  for (let i = 0; i < width; i++) {
    const [r, g, b] = sampleLigandPolarityRgb(i / (width - 1));
    const off = i * 4;
    data[off] = r;
    data[off + 1] = g;
    data[off + 2] = b;
    data[off + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, width, 1, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  cachedLigandPolarityRampTexture = tex;
  return tex;
}

/**
 * Builds a Three.js WebGPU / WebGL2 `MeshPhysicalMaterial` for `LigandSurface`,
 * delegating directly to `createComponentMaterial` so ligand surfaces receive the full
 * 12-material catalog, 72 real-world sub-presets, procedural normal/roughness maps, SSS,
 * clearcoat, sheen, anisotropy, iridescence, and optional polarity ramp.
 *
 * @param {object} appearance
 * @param {string | number} [effectiveHex]
 * @param {{ renderBackend?: 'webgpu' | 'webgl2' }} [ctx]
 * @returns {THREE.MeshPhysicalMaterial}
 */
export function createLigandSurfaceMaterial(
  appearance = {},
  effectiveHex = '#10b981',
  ctx = {}
) {
  const norm = normalizeSceneAppearance(appearance);
  const ligSpec = norm.components?.ligand || {};
  const usePolarityRamp =
    (norm.ligandSurfaceColorMode || 'polarity') === 'polarity' && ligSpec.colorMode !== 'uniform';
  const surfOp = Number.isFinite(Number(norm.ligandSurfaceOpacity))
    ? Math.min(1.0, Math.max(0.10, Number(norm.ligandSurfaceOpacity)))
    : 1.0;
  const compOp = Number.isFinite(Number(ligSpec.opacity))
    ? Math.min(1.0, Math.max(0.05, Number(ligSpec.opacity)))
    : 1.0;
  const effectiveOpacity = Math.min(surfOp, compOp);
  const resolvedColor = effectiveHex ?? ligSpec.color ?? '#10b981';

  const mat = createComponentMaterial(
    {
      ...ligSpec,
      colorMode: 'uniform',
      color: usePolarityRamp ? '#ffffff' : resolvedColor,
      opacity: effectiveOpacity,
    },
    {
      componentId: 'ligand',
      renderBackend: ctx.renderBackend || 'webgpu',
    }
  );
  if (usePolarityRamp) {
    mat.map = getLigandPolarityRampTexture();
    mat.needsUpdate = true;
  }
  mat.side = THREE.DoubleSide;
  mat.userData = {
    ...(mat.userData || {}),
    kiteComponentId: 'ligand',
    kiteSurfaceRole: 'ligand-surface',
    kiteRenderBackend: ctx.renderBackend || 'webgpu',
  };
  return mat;
}

export function hexStringToInt(hexStr, fallback = 0x64748b) {
  if (typeof hexStr === 'number' && Number.isFinite(hexStr)) {
    return hexStr >>> 0;
  }
  const cleaned = String(hexStr || '').trim().replace(/^#/, '');
  if (/^[0-9a-fA-F]{6}$/.test(cleaned)) {
    return parseInt(cleaned, 16);
  }
  return fallback;
}

/**
 * Builds a Three.js WebGPU `MeshPhysicalMaterial` for a scene component spec ("doku").
 *
 * @param {object} componentSpec
 * @param {{ element?: string | null, chainIndex?: number, componentId?: string, renderBackend?: 'webgpu' | 'webgl2' }} [ctx]
 * @returns {THREE.MeshPhysicalMaterial}
 */
export function createComponentMaterial(componentSpec, ctx = {}) {
  const isWebGL2 = ctx.renderBackend === 'webgl2';
  const matId =
    componentSpec?.material && MATERIAL_TEXTURE_DEFINITIONS[componentSpec.material]
      ? componentSpec.material
      : 'satin-studio';
  const matDef = MATERIAL_TEXTURE_DEFINITIONS[matId];
  const d = matDef.defaults;

  const elem = ctx.element ? String(ctx.element).trim().toUpperCase() : null;
  const chainIndex = Number.isInteger(ctx.chainIndex) && ctx.chainIndex >= 0 ? ctx.chainIndex : 0;
  const colorMode = componentSpec?.colorMode || 'uniform';

  let baseHex = hexStringToInt(componentSpec?.color, 0x64748b);
  if (colorMode === 'sasa') {
    baseHex = 0xffffff;
  } else if (colorMode === 'chain') {
    baseHex = STUDIO_CHAIN_PALETTE[chainIndex % STUDIO_CHAIN_PALETTE.length];
  } else if (colorMode === 'cpk' && elem && elem !== 'C') {
    baseHex = STUDIO_CPK_COLORS[elem] ?? baseHex;
  }

  const roughness = Number.isFinite(Number(componentSpec?.roughness))
    ? Math.min(1, Math.max(0, Number(componentSpec.roughness)))
    : d.roughness;
  const metalness = Number.isFinite(Number(componentSpec?.metalness))
    ? Math.min(1, Math.max(0, Number(componentSpec.metalness)))
    : d.metalness;
  const opacity = Number.isFinite(Number(componentSpec?.opacity))
    ? Math.min(1, Math.max(0.05, Number(componentSpec.opacity)))
    : d.opacity ?? 1.0;
  const textureScale = Number.isFinite(Number(componentSpec?.textureScale))
    ? Number(componentSpec.textureScale)
    : d.textureScale ?? 1.5;

  const baseColor = new THREE.Color(baseHex);
  const mp =
    componentSpec?.materialProfile && typeof componentSpec.materialProfile === 'object'
      ? componentSpec.materialProfile
      : null;
  const numOpt = (val, fallback) => (Number.isFinite(Number(val)) ? Number(val) : fallback);

  const params = {
    color: baseColor,
    roughness,
    metalness,
    clearcoat: numOpt(mp?.clearcoat, d.clearcoat ?? 0.0),
    clearcoatRoughness: numOpt(mp?.clearcoatRoughness, d.clearcoatRoughness ?? 0.2),
  };
  if (colorMode === 'sasa') {
    params.map = getSasaExposureRampTexture();
  }
  if (Number.isFinite(Number(mp?.ior)) && matId !== 'organic-sss' && matId !== 'frosted-glass') {
    params.ior = Number(mp.ior);
  }
  if (Number.isFinite(Number(mp?.sheen)) && Number(mp.sheen) > 0 && matId !== 'velvet-matte') {
    params.sheen = Number(mp.sheen);
    params.sheenRoughness = numOpt(mp.sheenRoughness, 0.42);
    params.sheenColor = mp.sheenColor
      ? new THREE.Color(hexStringToInt(mp.sheenColor, baseHex))
      : baseColor.clone().lerp(new THREE.Color(0xffffff), 0.32);
  }
  if (Number.isFinite(Number(mp?.anisotropy)) && Number(mp.anisotropy) > 0 && matId !== 'brushed-metal') {
    params.anisotropy = Number(mp.anisotropy);
  }
  if (Number.isFinite(Number(mp?.iridescence)) && Number(mp.iridescence) > 0 && matId !== 'iridescent-pearl') {
    params.iridescence = Number(mp.iridescence);
    params.iridescenceIOR = numOpt(mp.iridescenceIOR, 1.42);
    params.iridescenceThicknessMinimum = numOpt(mp.iridescenceThicknessMinimum, 120);
    params.iridescenceThicknessMaximum = numOpt(mp.iridescenceThicknessMaximum, 420);
  }

  if (matId === 'organic-sss') {
    const sss = componentSpec?.sssProfile && typeof componentSpec.sssProfile === 'object'
      ? componentSpec.sssProfile
      : null;
    const hsl = { h: 0, s: 0, l: 0 };
    baseColor.getHSL(hsl);
    const isLightCeramic = hsl.l > 0.62;
    const warmScatterColor = sss?.attenuationColor
      ? new THREE.Color(hexStringToInt(sss.attenuationColor, baseHex))
      : new THREE.Color().setHSL(
          isLightCeramic ? Math.max(0.04, Math.min(0.11, hsl.h - 0.015)) : hsl.h,
          isLightCeramic ? Math.min(0.68, Math.max(0.32, hsl.s + 0.18)) : Math.min(0.95, hsl.s + 0.06),
          isLightCeramic ? Math.max(0.28, hsl.l * 0.48) : Math.max(0.16, hsl.l * 0.78)
        );
    if (isWebGL2) {
      params.color = isLightCeramic
        ? baseColor.clone()
        : baseColor.clone().lerp(new THREE.Color(0xffffff), 0.14);
      params.transmission = 0;
      params.sheen = isLightCeramic ? 0.72 : 0.62;
      params.sheenRoughness = isLightCeramic ? 0.44 : 0.48;
      params.sheenColor = isLightCeramic
        ? warmScatterColor.clone().lerp(new THREE.Color(0xfff1dc), 0.45)
        : baseColor.clone().lerp(new THREE.Color(0xffffff), 0.45);
      params.clearcoat = Number.isFinite(Number(sss?.clearcoat))
        ? Number(sss.clearcoat)
        : (isLightCeramic ? 0.14 : Math.max(d.clearcoat ?? 0.34, 0.38));
      params.clearcoatRoughness = Number.isFinite(Number(sss?.clearcoatRoughness))
        ? Number(sss.clearcoatRoughness)
        : (isLightCeramic ? 0.36 : (d.clearcoatRoughness ?? 0.18));
      params.transparent = false;
      params.opacity = 1.0;
    } else if (sss || isLightCeramic) {
      const lift = Number.isFinite(Number(sss?.albedoLift)) ? Number(sss.albedoLift) : 0.14;
      params.color = lift > 0
        ? baseColor.clone().lerp(new THREE.Color(0xfffaf2), lift)
        : baseColor.clone();
      params.ior = Number.isFinite(Number(sss?.ior)) ? Number(sss.ior) : (d.ior ?? 1.38);
      params.transmission = Number.isFinite(Number(sss?.transmission)) ? Number(sss.transmission) : 0.48;
      params.thickness = Number.isFinite(Number(sss?.thickness)) ? Number(sss.thickness) : 5.2;
      params.attenuationDistance = Number.isFinite(Number(sss?.attenuationDistance))
        ? Number(sss.attenuationDistance)
        : 1.95;
      params.attenuationColor = warmScatterColor;
      params.clearcoat = Number.isFinite(Number(sss?.clearcoat)) ? Number(sss.clearcoat) : 0.12;
      params.clearcoatRoughness = Number.isFinite(Number(sss?.clearcoatRoughness))
        ? Number(sss.clearcoatRoughness)
        : 0.34;
      if (Number.isFinite(Number(sss?.iridescence)) && Number(sss.iridescence) > 0) {
        params.iridescence = Number(sss.iridescence);
        params.iridescenceIOR = Number.isFinite(Number(sss?.iridescenceIOR)) ? Number(sss.iridescenceIOR) : 1.38;
        params.iridescenceThicknessMinimum = 140;
        params.iridescenceThicknessMaximum = 420;
      }
      params.transparent = false;
      params.opacity = 1.0;
    } else {
      params.color = baseColor.clone().lerp(new THREE.Color(0xffffff), 0.68);
      params.ior = d.ior ?? 1.38;
      params.transmission = 0.92;
      params.thickness = d.thickness ?? 6.0;
      params.attenuationDistance = d.attenuationDistance ?? 2.0;
      params.attenuationColor = baseColor.clone();
      params.transparent = false;
      params.opacity = 1.0;
    }
    params._kiteWarmScatterColor = warmScatterColor;
    params._kiteIsLightCeramicSss = Boolean(sss || isLightCeramic);
    params._kiteSssProfile = sss;
  } else if (matId === 'frosted-glass') {
    const fresnelFalloff = Math.min(
      1.0,
      Math.max(0.0, numOpt(mp?.fresnelFalloff, d.fresnelFalloff ?? 0.72))
    );
    const glassTransmission = Math.min(
      1.0,
      Math.max(0.0, numOpt(mp?.transmission, d.transmission ?? 0.94))
    );
    const glassIor = Math.min(2.4, Math.max(1.0, numOpt(mp?.ior, d.ior ?? 1.24)));
    const glassThickness = Math.min(6.0, Math.max(0.0, numOpt(mp?.thickness, d.thickness ?? 0.0)));
    const glassDispersion = Math.min(3.0, Math.max(0.0, numOpt(mp?.dispersion, d.dispersion ?? 0.0)));
    // Fresnel Falloff controls grazing dielectric edge reflection (`specularIntensity` 0..1.8 + `clearcoat` 0..1)
    const specInt = Number.isFinite(Number(mp?.specularIntensity))
      ? Number(mp.specularIntensity)
      : Math.round((0.10 + fresnelFalloff * 1.70) * 1000) / 1000;
    const glassClearcoat = Number.isFinite(Number(mp?.clearcoat))
      ? Math.min(1.0, Math.max(0.0, Number(mp.clearcoat) * (0.25 + 0.75 * fresnelFalloff)))
      : Math.round(fresnelFalloff * 100) / 100;

    if (isWebGL2) {
      params.color = baseColor.clone().lerp(new THREE.Color(0xffffff), 0.42);
      params.ior = glassIor;
      params.specularIntensity = specInt;
      params.transmission = 0;
      params.transparent = true;
      params.opacity = Math.round(Math.min(0.45, Math.max(0.10, opacity * (1.0 - glassTransmission * 0.66))) * 1000) / 1000;
      params.depthWrite = false;
      params.roughness = Math.max(roughness, 0.04);
      params.clearcoat = glassClearcoat;
      params.clearcoatRoughness = numOpt(mp?.clearcoatRoughness, 0.05);
      params.sheen = Math.round(fresnelFalloff * 0.65 * 100) / 100;
      params.sheenRoughness = 0.25;
      params.sheenColor = baseColor.clone().lerp(new THREE.Color(0xffffff), 0.65);
    } else {
      // Pure physical dielectric glass: keep tint clean (avoid washing out smoked/colored glass)
      // and use `thickness = 0` (`thinWall = true` in three-gpu-pathtracer) for distortion-free
      // Fresnel molecular shells, or `thickness > 0` for solid Beer-Lambert refractive volume.
      params.color =
        glassThickness <= 0.01
          ? baseColor.clone().lerp(new THREE.Color(0xffffff), 0.45)
          : baseColor.clone().lerp(new THREE.Color(0xffffff), 0.72);
      params.ior = glassIor;
      params.specularIntensity = specInt;
      params.transmission = glassTransmission;
      params.thickness = glassThickness;
      params.dispersion = glassDispersion;
      params.attenuationDistance = numOpt(mp?.attenuationDistance, d.attenuationDistance ?? 12.0);
      params.attenuationColor = mp?.attenuationColor
        ? new THREE.Color(hexStringToInt(mp.attenuationColor, baseHex))
        : baseColor.clone();
      params.clearcoat = glassClearcoat;
      params.clearcoatRoughness = numOpt(mp?.clearcoatRoughness, 0.04);
      params.transparent = opacity < 0.99;
      params.opacity = opacity;
    }
  } else if (opacity < 0.99) {
    params.transparent = true;
    params.opacity = opacity;
    params.depthWrite = false;
  }

  if (matId === 'velvet-matte') {
    params.sheen = numOpt(mp?.sheen, d.sheen ?? 0.92);
    params.sheenRoughness = numOpt(mp?.sheenRoughness, d.sheenRoughness ?? 0.45);
    params.sheenColor = mp?.sheenColor
      ? new THREE.Color(hexStringToInt(mp.sheenColor, baseHex))
      : baseColor.clone().lerp(new THREE.Color(0xffffff), 0.35);
  }
  if (matId === 'iridescent-pearl') {
    params.iridescence = numOpt(mp?.iridescence, d.iridescence ?? 0.92);
    params.iridescenceIOR = numOpt(mp?.iridescenceIOR, d.iridescenceIOR ?? 1.42);
    params.iridescenceThicknessMinimum = numOpt(mp?.iridescenceThicknessMinimum, 120);
    params.iridescenceThicknessMaximum = numOpt(mp?.iridescenceThicknessMaximum, 420);
  }
  if (matId === 'brushed-metal') {
    params.anisotropy = numOpt(mp?.anisotropy, d.anisotropy ?? 0.65);
  }
  if (matId === 'emissive-glow') {
    params.emissive = baseColor.clone();
    params.emissiveIntensity = numOpt(mp?.emissiveIntensity, d.emissiveIntensity ?? 1.8);
  }

  const texPair = getProceduralTexturePair(matDef.textureKind, textureScale);
  if (texPair) {
    params.normalMap = texPair.normalMap;
    params.roughnessMap = texPair.roughnessMap;
    const defaultNs =
      matDef.textureKind === 'frosted'
        ? 0.45
        : matDef.textureKind === 'brushed'
          ? 0.55
          : 0.65;
    const ns = numOpt(mp?.normalScale, defaultNs);
    params.normalScale = new THREE.Vector2(ns, ns);
  }

  const warmScatterMeta = params._kiteWarmScatterColor;
  const isLightCeramicSss = Boolean(params._kiteIsLightCeramicSss);
  const sssProfileMeta = params._kiteSssProfile || null;
  delete params._kiteWarmScatterColor;
  delete params._kiteIsLightCeramicSss;
  delete params._kiteSssProfile;

  const mat = new THREE.MeshPhysicalMaterial(params);
  if (matId === 'organic-sss' && !isWebGL2) {
    mat.scatterStrength = Number.isFinite(Number(sssProfileMeta?.scatterStrength))
      ? Number(sssProfileMeta.scatterStrength)
      : (isLightCeramicSss ? 0.90 : (d.scatterStrength ?? 0.88));
    mat.multiscatterColor = sssProfileMeta?.multiscatterColor
      ? new THREE.Color(hexStringToInt(sssProfileMeta.multiscatterColor, baseHex))
      : isLightCeramicSss && warmScatterMeta
        ? baseColor.clone().lerp(warmScatterMeta, 0.38)
        : baseColor.clone().lerp(new THREE.Color(0xffffff), 0.35);
    mat.scatterAnisotropy = Number.isFinite(Number(sssProfileMeta?.scatterAnisotropy))
      ? Number(sssProfileMeta.scatterAnisotropy)
      : (isLightCeramicSss ? 0.36 : (d.scatterAnisotropy ?? 0.32));
  }
  mat.userData = {
    ...(mat.userData || {}),
    kiteComponentId: ctx.componentId || null,
    kiteMaterialId: matId,
  };
  return mat;
}

/**
 * Resolves HDRI lighting, tone mapping, exposure, and background color from `SceneAppearance`.
 * Pure-white & light backgrounds with `light-lab` produce clean publication figures matching Mol*.
 *
 * @param {object} sceneAppearance
 */
export function resolveStudioEnvironment(sceneAppearance = {}) {
  const norm = normalizeSceneAppearance(sceneAppearance);
  const bgOpt = STUDIO_BACKGROUND_OPTIONS.find((b) => b.id === norm.background);
  const bgHex = hexStringToInt(norm.backgroundHex || bgOpt?.hex || '#ffffff', 0xffffff);
  const shadowStrength = Number.isFinite(Number(norm.shadowStrength))
    ? Math.min(1.0, Math.max(0.0, Number(norm.shadowStrength)))
    : 0.5;
  const castShadows = norm.castShadows !== false;

  let baseEnv;
  if (norm.lighting === 'sculpted-studio') {
    baseEnv = {
      hdri: 'sculpted-studio',
      bgColor: bgHex,
      envIntensity: 0.56,
      fStop: 18.0,
      toneMapping: THREE.NeutralToneMapping,
      exposure: 1.08,
      lights: [
        // Tight raking studio key light: crisp yet smooth contact shadows on the SSS clay pocket
        { studioPos: [30, 32, 16], color: 0xfff8ef, intensity: 28.0, w: 8, h: 8 },
        // Warm subsurface rim/backlight: drives translucent amber-beige glow on thin pocket lips
        { studioPos: [-22, 18, -32], color: 0xffcfa0, intensity: 18.0, w: 15, h: 15 },
        // Soft cool fill: keeps shaded crevices luminous and clean without washing out AO
        { studioPos: [-30, 14, 24], color: 0xe2eeff, intensity: 3.6, w: 24, h: 24 },
      ],
    };
  } else if (norm.lighting === 'warm-studio') {
    baseEnv = {
      hdri: 'warm-studio',
      bgColor: bgHex,
      envIntensity: 0.96,
      fStop: 12.0,
      toneMapping: THREE.ACESFilmicToneMapping,
      exposure: 1.0,
      lights: [
        { studioPos: [28, 32, 30], color: 0xfff8f0, intensity: 4.8, w: 20, h: 20 },
        { studioPos: [-22, 14, -36], color: 0xff8a47, intensity: 14.0, w: 26, h: 26 },
        { studioPos: [-24, -12, 26], color: 0xcfe4ff, intensity: 2.5, w: 20, h: 20 },
      ],
    };
  } else if (norm.lighting === 'dark-jewel') {
    baseEnv = {
      hdri: 'dark-jewel',
      bgColor: bgHex,
      envIntensity: 1.18,
      fStop: 11.0,
      toneMapping: THREE.ACESFilmicToneMapping,
      exposure: 1.08,
      lights: [
        { studioPos: [28, 32, 28], color: 0xeef7ff, intensity: 8.0, w: 20, h: 20 },
        { studioPos: [-26, 16, -34], color: 0x7dd3fc, intensity: 12.0, w: 26, h: 26 },
        { studioPos: [-16, -24, 24], color: 0xffd2b3, intensity: 4.5, w: 20, h: 20 },
      ],
    };
  } else {
    // 'light-lab' (Publication Light Lab)
    baseEnv = {
      hdri: 'light-lab',
      bgColor: bgHex,
      envIntensity: 1.12,
      fStop: 32.0,
      toneMapping: THREE.NeutralToneMapping,
      exposure: 1.04,
      lights: [
        { studioPos: [26, 34, 32], color: 0xffffff, intensity: 5.5, w: 28, h: 28 },
        { studioPos: [-28, 16, 22], color: 0xf4f8ff, intensity: 3.4, w: 24, h: 24 },
        { studioPos: [-20, -14, -26], color: 0xf8fafc, intensity: 2.8, w: 22, h: 22 },
      ],
    };
  }

  // Physically modulate shadow contrast & penumbra sharpness around neutral 0.50:
  // 0.00 -> broad diffuse wrap (soft/minimal shadow), 0.50 -> exact calibrated baseline,
  // 1.00 -> tighter directional key + darker ambient fill (deep, crisp sculpted shadows).
  const effStrength = castShadows ? shadowStrength : 0.0;
  const t = (effStrength - 0.5) * 2.0; // [-1, +1]
  const envMult = t >= 0 ? 1.0 - 0.64 * t : 1.0 + 0.32 * (-t);
  const keySizeMult = t >= 0 ? 1.0 - 0.48 * t : 1.0 + 0.65 * (-t);
  const keyFluxMult = t >= 0 ? 1.0 + 0.80 * t : 1.0 - 0.60 * (-t);
  const keyRadMult = keyFluxMult / (keySizeMult * keySizeMult);
  const fillMult = t >= 0 ? 1.0 - 0.65 * t : 1.0 + 0.25 * (-t);

  const manualRig = norm.lightRig?.enabled && Array.isArray(norm.lightRig.lights) ? norm.lightRig : null;
  const resolvedLights = baseEnv.lights.map((lc, idx) => {
    const modLight =
      idx === 0
        ? {
            ...lc,
            w: Math.round(lc.w * keySizeMult * 100) / 100,
            h: Math.round(lc.h * keySizeMult * 100) / 100,
            intensity: Math.round(lc.intensity * keyRadMult * 1000) / 1000,
            webglIntensity: Math.round(lc.intensity * keyFluxMult * 1000) / 1000,
            enabled: true,
            sizeScale: 1.0,
          }
        : {
            ...lc,
            intensity: Math.round(lc.intensity * fillMult * 1000) / 1000,
            webglIntensity: Math.round(lc.intensity * fillMult * 1000) / 1000,
            enabled: true,
            sizeScale: 1.0,
          };

    if (!manualRig) {
      return modLight;
    }

    const rl = manualRig.lights[idx];
    if (!rl) {
      return modLight;
    }

    const studioPos = sphericalToStudioPos(rl);
    const sizeScale = Math.max(0.35, Math.min(2.5, Number(rl.size) || 1.0));
    const intensityScale = Math.max(0.0, Math.min(3.0, Number(rl.intensity) ?? 1.0));
    const isEnabled = rl.enabled !== false && intensityScale > 0.0001;
    const color = hexStringToInt(rl.color, modLight.color);

    if (!isEnabled) {
      return {
        ...modLight,
        studioPos,
        color,
        w: Math.round(modLight.w * sizeScale * 100) / 100,
        h: Math.round(modLight.h * sizeScale * 100) / 100,
        intensity: 0,
        webglIntensity: 0,
        enabled: false,
        sizeScale,
      };
    }

    // Flux-compensated radiance: widening an area light softens shadows without changing total brightness.
    const fluxCompRad = intensityScale / (sizeScale * sizeScale);
    return {
      ...modLight,
      studioPos,
      color,
      w: Math.round(modLight.w * sizeScale * 100) / 100,
      h: Math.round(modLight.h * sizeScale * 100) / 100,
      intensity: Math.round(modLight.intensity * fluxCompRad * 1000) / 1000,
      webglIntensity: Math.round(modLight.webglIntensity * intensityScale * 1000) / 1000,
      enabled: true,
      sizeScale,
    };
  });

  return {
    ...baseEnv,
    shadowStrength: effStrength,
    keyFluxMult,
    envIntensity: Math.round(baseEnv.envIntensity * envMult * 1000) / 1000,
    lights: resolvedLights,
  };
}
