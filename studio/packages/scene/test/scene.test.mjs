import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  CARTOON_QUALITY_OPTIONS,
  CRYSTAL_LIGAND_STYLE_OPTIONS,
  DEFAULT_CAMERA_FOV_DEG,
  DEFAULT_RESIDUE_LABEL_CONFIG,
  LIGAND_STYLE_OPTIONS,
  LIGAND_SURFACE_COLOR_OPTIONS,
  LIGAND_SURFACE_MODE_OPTIONS,
  MATERIAL_SUBPRESETS,
  MATERIAL_TEXTURE_DEFINITIONS,
  RESIDUE_LABEL_FORMATS,
  SCENE_COMPONENT_IDS,
  SCENE_COMPONENT_META,
  SSS_SURFACE_PRESETS,
  STUDIO_LIGHT_RIG_TEMPLATES,
  STUDIO_LIGHT_SLOT_META,
  STUDIO_STYLE_PRESETS,
  SURFACE_MODE_OPTIONS,
  SURFACE_QUALITY_OPTIONS,
  VIEW_SHORTCUTS,
  applyLightRigTemplate,
  applyMaterialSubPresetToComponent,
  applySssSurfacePresetToAppearance,
  applyStylePresetToAppearance,
  centeredToCrystalCoords,
  clampGridBox,
  computeAutoGridBoxFromPdb,
  computeLigandCentroidFromPdb,
  createDefaultLightRig,
  createDefaultResidueOverrides,
  createDefaultSceneAppearance,
  createDefaultViewOptics,
  crystalToStudioCamera,
  evaluateFrontBackFogFactor,
  extractLigandAtomsFromPdb,
  extractRepresentationsFromAppearance,
  formatResidueLabel,
  getMaterialSubPresets,
  gridBoxBounds,
  kelvinToHex,
  mergeRepresentationsIntoAppearance,
  normalizeBookmarkCameraSnapshot,
  normalizeLightRig,
  normalizeResidueKey,
  normalizeResidueLabelConfig,
  resolveMaterialSubPreset,
  normalizeResidueOverrides,
  normalizeSceneAppearance,
  normalizeViewOptics,
  parseResidueKey,
  parsedComplexToPdbText,
  resolveResidueLabels,
  resolveSceneAppearanceFromBookmark,
  resolveSurfaceQualitySpec,
  RESIDUE_HIGHLIGHT_PALETTE,
  sampleLigandPolarityHex,
  sampleLigandPolarityRgb,
  sphericalToStudioPos,
  studioPosToSpherical,
  studioToCrystalCamera,
} from '../src/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const fixturesDir = path.resolve(__dirname, '../../../fixtures');

function assertNearVec3(actual, expected, eps = 1e-4, label = 'vec3') {
  assert.equal(actual.length, 3, `${label} length should be 3`);
  for (let i = 0; i < 3; i++) {
    assert.ok(
      Math.abs(actual[i] - expected[i]) <= eps,
      `${label}[${i}] expected ${expected[i]} +/- ${eps}, got ${actual[i]}`
    );
  }
}

const pdb2hyy = fs.readFileSync(path.join(fixturesDir, '2HYY.pdb'), 'utf8');
const pdb3htb = fs.readFileSync(path.join(fixturesDir, '3HTB.pdb'), 'utf8');

// 1. Ligand extraction & centroid consistency with Rust StudioCore (37 STI atoms, 10 JZ4 atoms)
const stiAtoms = extractLigandAtomsFromPdb(pdb2hyy, 'STI');
assert.equal(stiAtoms.length, 37, '2HYY STI heavy atom count must be 37');

const stiAutoAtoms = extractLigandAtomsFromPdb(pdb2hyy);
assert.equal(stiAutoAtoms.length, 37, '2HYY auto-detected ligand atom count must be 37');

const jz4Atoms = extractLigandAtomsFromPdb(pdb3htb, 'JZ4');
assert.equal(jz4Atoms.length, 10, '3HTB JZ4 heavy atom count must be 10');

const c2hyy = computeLigandCentroidFromPdb(pdb2hyy, 'STI');
const c2hyyAuto = computeLigandCentroidFromPdb(pdb2hyy);
assertNearVec3(c2hyy, c2hyyAuto, 1e-9, '2HYY explicit vs auto centroid');
assertNearVec3(c2hyy, [14.2514, 15.2825, 17.6323], 1e-3, '2HYY STI centroid matches Rust StudioCore');
assert.ok(c2hyy.every((v) => Number.isFinite(v)), '2HYY centroid must be finite');
assert.ok(Math.hypot(...c2hyy) > 1.0, '2HYY crystal ligand centroid is non-zero');

const c3htb = computeLigandCentroidFromPdb(pdb3htb, 'JZ4');
assert.ok(c3htb.every((v) => Number.isFinite(v)), '3HTB centroid must be finite');
assert.ok(Math.hypot(...c3htb) > 1.0, '3HTB crystal ligand centroid is non-zero');

// 2. Crystal <-> Studio camera conversions round-trip with < 1e-6 error
const crystalCam = {
  position: [c2hyy[0] + 24.5, c2hyy[1] - 12.25, c2hyy[2] + 38.0],
  target: [c2hyy[0] + 0.5, c2hyy[1] - 1.2, c2hyy[2] + 0.3],
  up: [0.0, 2.0, 0.0], // non-unit up should be normalized cleanly
  fovDeg: 38.5,
};

const studioCam = crystalToStudioCamera(crystalCam, c2hyy);
assertNearVec3(studioCam.position, [24.5, -12.25, 38.0], 1e-6, 'studioCam.position');
assertNearVec3(studioCam.target, [0.5, -1.2, 0.3], 1e-6, 'studioCam.target');
assertNearVec3(studioCam.up, [0.0, 1.0, 0.0], 1e-6, 'studioCam.up normalized');
assert.equal(studioCam.fovDeg, 38.5);

const roundTripCrystal = studioToCrystalCamera(studioCam, c2hyy);
assertNearVec3(roundTripCrystal.position, crystalCam.position, 1e-6, 'roundTrip position');
assertNearVec3(roundTripCrystal.target, crystalCam.target, 1e-6, 'roundTrip target');
assertNearVec3(roundTripCrystal.up, [0, 1, 0], 1e-6, 'roundTrip up');
assert.equal(roundTripCrystal.fovDeg, 38.5);

// Default fov fallback check
const camDefaultFov = crystalToStudioCamera({ position: [10, 20, 30], target: [1, 2, 3] }, [1, 2, 3]);
assert.equal(camDefaultFov.fovDeg, DEFAULT_CAMERA_FOV_DEG);
assertNearVec3(camDefaultFov.target, [0, 0, 0], 1e-9);

// 3. Centered -> Crystal flat Float32Array coordinate conversion
const centeredFlat = new Float32Array([0, 0, 0, 1.5, -2.5, 3.25]);
const crystalFlat = centeredToCrystalCoords(centeredFlat, [10, 20, 30]);
assert.equal(crystalFlat.length, 6);
assertNearVec3([crystalFlat[0], crystalFlat[1], crystalFlat[2]], [10, 20, 30], 1e-5);
assertNearVec3([crystalFlat[3], crystalFlat[4], crystalFlat[5]], [11.5, 17.5, 33.25], 1e-5);

// 4. GridBox clamping & bounds
const clamped = clampGridBox({
  center: [12.5, -4.0, 8.25],
  size: [2.0, 22.0, 150.0],
  padding_angstrom: 4.5,
});
assertNearVec3(clamped.center, [12.5, -4.0, 8.25], 1e-6);
assertNearVec3(clamped.size, [6.0, 22.0, 80.0], 1e-6);
assert.equal(clamped.padding_angstrom, 4.5);

const bounds = gridBoxBounds({ center: [10, 20, 30], size: [16, 20, 24] });
assertNearVec3(bounds.min, [2, 10, 18], 1e-6);
assertNearVec3(bounds.max, [18, 30, 42], 1e-6);
assertNearVec3(bounds.halfSize, [8, 10, 12], 1e-6);
assert.equal(bounds.volumeAngstrom3, 16 * 20 * 24);
assert.equal(bounds.corners.length, 8);

const autoBox = computeAutoGridBoxFromPdb(pdb2hyy, 'STI', 4.0);
assert.ok(autoBox.size.every((s) => s >= 12.0 && s <= 50.0), '2HYY auto grid box dimensions plausible');

// 5. Reconstructed PDB from ParsedComplex preserves crystal ligand centroid
const mockParsed = {
  summary: { id: '3HTB', title: '3HTB test' },
  centroid: c3htb,
  protein_atoms: [],
  ligand_atoms: jz4Atoms.map((a, idx) => ({
    id: { atom_name: a.name, res_name: a.resName, chain: a.chain, res_seq: a.resSeq, alt_loc: ' ', ins_code: ' ' },
    serial: idx + 1,
    x: a.x - c3htb[0],
    y: a.y - c3htb[1],
    z: a.z - c3htb[2],
    elem: a.elem,
    is_hetatm: true,
  })),
};
const rebuiltPdb = parsedComplexToPdbText(mockParsed);
const rebuiltCentroid = computeLigandCentroidFromPdb(rebuiltPdb, 'JZ4');
assertNearVec3(rebuiltCentroid, c3htb, 2e-3, 'rebuilt PDB crystal centroid');

// 6. Residue label formats (default Asp18, all built-in formats, insertion codes, custom templates)
const asp18 = { chain: 'A', res_seq: 18, ins_code: '', res_name: 'ASP', code1: 'D', ca_coords: [1, 2, 3], is_pocket: true };
assert.equal(DEFAULT_RESIDUE_LABEL_CONFIG.format, 'title3_num');
assert.equal(formatResidueLabel(asp18), 'Asp18');
assert.equal(formatResidueLabel(asp18, { format: 'upper3_num' }), 'ASP18');
assert.equal(formatResidueLabel(asp18, { format: 'code1_num' }), 'D18');
assert.equal(formatResidueLabel(asp18, { format: 'chain_title3_num' }), 'A:Asp18');
assert.equal(formatResidueLabel(asp18, { format: 'title3_num_chain' }), 'Asp18 (A)');
assert.equal(formatResidueLabel(asp18, { format: 'title3_space_num' }), 'Asp 18');
assert.equal(
  formatResidueLabel({ chain: 'B', res_seq: 100, ins_code: 'A', res_name: 'HIS', code1: 'H' }, { format: 'custom', customTemplate: '{chain}:{RES}-{num}({1})' }),
  'B:HIS-100A(H)'
);
assert.equal(RESIDUE_LABEL_FORMATS.length, 7);

// 7. resolveResidueLabels scopes (off, interacting, pocket, pinned, all) + deduplication
const sampleSeq = {
  chains: [
    {
      chain_id: 'A',
      residues: [
        { chain: 'A', res_seq: 18, ins_code: '', res_name: 'ASP', code1: 'D', ca_coords: [1, 2, 3], is_pocket: true },
        { chain: 'A', res_seq: 18, ins_code: 'A', res_name: 'ASP', code1: 'D', ca_coords: [1.5, 2, 3], is_pocket: true },
        { chain: 'A', res_seq: 25, ins_code: '', res_name: 'ASP', code1: 'D', ca_coords: [4, 5, 6], is_pocket: true },
        { chain: 'A', res_seq: 90, ins_code: '', res_name: 'THR', code1: 'T', ca_coords: [9, 9, 9], is_pocket: false },
      ],
    },
  ],
};
const sampleInteractions = [{ chain: 'A', res_seq: 25 }];
assert.equal(resolveResidueLabels(sampleSeq, sampleInteractions, { scope: 'off' }).length, 0);
const interLabels = resolveResidueLabels(sampleSeq, sampleInteractions, { scope: 'interacting', pinnedKeys: ['A:90'] });
assert.deepEqual(interLabels.map((l) => l.text), ['Asp25', 'Thr90']);
const pocketLabels = resolveResidueLabels(sampleSeq, sampleInteractions, { scope: 'pocket' });
assert.deepEqual(pocketLabels.map((l) => l.text), ['Asp18', 'Asp25']);
const pinnedLabels = resolveResidueLabels(sampleSeq, sampleInteractions, { scope: 'pinned', pinnedKeys: ['A:18'] });
assert.deepEqual(pinnedLabels.map((l) => l.text), ['Asp18']);
assert.equal(resolveResidueLabels(sampleSeq, sampleInteractions, { scope: 'all' }).length, 3);
assert.equal(normalizeResidueLabelConfig({ fontSize: 99, scope: 'invalid' }).fontSize, 20);

// 8. Scene appearance, 12 materials, VIEW_SHORTCUTS, and preset visibility preservation
assert.equal(Object.keys(MATERIAL_TEXTURE_DEFINITIONS).length, 12);
assert.equal(SCENE_COMPONENT_IDS.length, 7);
assert.ok(SCENE_COMPONENT_IDS.includes('crystalLigand'));
assert.deepEqual(SCENE_COMPONENT_META.crystalLigand.allowColorModes, ['cpk', 'uniform']);
assert.equal(STUDIO_STYLE_PRESETS[0].id, 'active-scene');

const baseApp = createDefaultSceneAppearance();
assert.equal(baseApp.presetId, 'active-scene');
assert.equal(baseApp.sssPresetId, 'warm-beeswax');
assert.equal(baseApp.backgroundHex, '#ffffff');
assert.equal(baseApp.lighting, 'light-lab');
assert.equal(baseApp.ambientOcclusion, 0.62);
assert.equal(baseApp.castShadows, true);
assert.equal(baseApp.components.surface.material, 'organic-sss');
assert.equal(baseApp.components.surface.color, '#ebd8be');
assert.equal(baseApp.components.surface.roughness, 0.34);
assert.equal(baseApp.components.surface.opacity, 1.0);
assert.equal(baseApp.components.surface.sssProfile?.transmission, 0.64);
assert.equal(baseApp.components.surface.sssProfile?.attenuationColor, '#c27d3b');
assert.equal(SSS_SURFACE_PRESETS.length, 10);
assert.equal(SSS_SURFACE_PRESETS[0].id, 'warm-beeswax');
assert.equal(STUDIO_STYLE_PRESETS[1].id, 'clay-matte-surface');
const clayPresetApp = applyStylePresetToAppearance(baseApp, 'clay-matte-surface', { applyVisibility: true });
assert.equal(clayPresetApp.lighting, 'light-lab');
assert.equal(clayPresetApp.ambientOcclusion, 0.62);
assert.equal(clayPresetApp.castShadows, true);
assert.equal(clayPresetApp.components.surface.material, 'organic-sss');
assert.equal(clayPresetApp.components.surface.color, '#ebd8be');
assert.equal(clayPresetApp.components.surface.opacity, 1.0);
const jadeSssApp = applySssSurfacePresetToAppearance(baseApp, 'celadon-jade-porcelain', { applyVisibility: true });
assert.equal(jadeSssApp.sssPresetId, 'celadon-jade-porcelain');
assert.equal(jadeSssApp.components.surface.visible, true);
assert.equal(jadeSssApp.components.surface.color, '#e5eee8');
assert.equal(jadeSssApp.components.surface.sssProfile?.attenuationColor, '#6da38b');
assert.equal(jadeSssApp.ambientOcclusion, 0.55);

// Top Lighting & Cast Shadows stay pinned across all 10 SSS presets and Style presets by default
const sculptedBase = normalizeSceneAppearance({
  ...baseApp,
  lighting: 'sculpted-studio',
  background: 'light-studio',
  castShadows: false,
});
for (const p of SSS_SURFACE_PRESETS) {
  const sssApplied = applySssSurfacePresetToAppearance(sculptedBase, p.id, { applyVisibility: true });
  assert.equal(sssApplied.lighting, 'sculpted-studio', `SSS preset ${p.id} must preserve top lighting`);
  assert.equal(sssApplied.background, 'light-studio', `SSS preset ${p.id} must preserve top background`);
  assert.equal(sssApplied.castShadows, false, `SSS preset ${p.id} must preserve castShadows`);
}
for (const sp of STUDIO_STYLE_PRESETS) {
  const styleApplied = applyStylePresetToAppearance(sculptedBase, sp.id, {
    applyVisibility: false,
    activeSceneSnapshot: baseApp,
  });
  assert.equal(styleApplied.lighting, 'sculpted-studio', `Style preset ${sp.id} must preserve top lighting`);
  assert.equal(styleApplied.castShadows, false, `Style preset ${sp.id} must preserve castShadows`);
}
const explicitResetSss = applySssSurfacePresetToAppearance(sculptedBase, 'warm-beeswax', {
  applyVisibility: true,
  preserveLighting: false,
});
assert.equal(explicitResetSss.lighting, 'light-lab');
assert.equal(explicitResetSss.background, 'white');
assert.equal(explicitResetSss.castShadows, true);
const explicitResetStyle = applyStylePresetToAppearance(sculptedBase, 'waxy-sss', {
  preserveLighting: false,
});
assert.equal(explicitResetStyle.lighting, 'warm-studio');

// 12-material real-world contextual sub-presets (72 finishes total) & per-component application
const matIds = Object.keys(MATERIAL_TEXTURE_DEFINITIONS);
assert.equal(Object.keys(MATERIAL_SUBPRESETS).length, 12);
let totalSubPresets = 0;
for (const mid of matIds) {
  const subs = getMaterialSubPresets(mid);
  assert.ok(Array.isArray(subs) && subs.length >= 5, `${mid} must define >=5 real-world sub-presets`);
  totalSubPresets += subs.length;
  assert.equal(resolveMaterialSubPreset(mid, 'nonexistent').id, subs[0].id);
}
assert.equal(totalSubPresets, 72);
assert.equal(getMaterialSubPresets('organic-sss'), SSS_SURFACE_PRESETS);

const silkCartoon = applyMaterialSubPresetToComponent(sculptedBase, 'cartoon', 'silk-ribbon-satin', {
  applyColor: false,
});
assert.equal(silkCartoon.lighting, 'sculpted-studio');
assert.equal(silkCartoon.castShadows, false);
assert.equal(silkCartoon.components.cartoon.subPresetId, 'silk-ribbon-satin');
assert.equal(silkCartoon.components.cartoon.color, sculptedBase.components.cartoon.color);
assert.equal(silkCartoon.components.cartoon.materialProfile?.sheen, 0.68);
assert.equal(silkCartoon.components.cartoon.roughness, 0.28);

const silkWithColor = applyMaterialSubPresetToComponent(sculptedBase, 'cartoon', 'silk-ribbon-satin', {
  applyColor: true,
});
assert.equal(silkWithColor.components.cartoon.color, '#5ea69b');

const honeySurf = applyMaterialSubPresetToComponent(sculptedBase, 'surface', 'translucent-honey-gel', {
  applyColor: true,
});
assert.equal(honeySurf.lighting, 'sculpted-studio');
assert.equal(honeySurf.sssPresetId, 'translucent-honey-gel');
assert.equal(honeySurf.components.surface.subPresetId, 'translucent-honey-gel');
assert.equal(honeySurf.components.surface.sssProfile?.transmission, 0.88);
assert.equal(normalizeSceneAppearance(silkCartoon).components.cartoon.subPresetId, 'silk-ribbon-satin');
assert.equal(baseApp.crystalLigandStyle, 'sticks');
assert.equal(baseApp.components.crystalLigand.visible, true);
assert.equal(baseApp.components.crystalLigand.colorMode, 'uniform');
assert.equal(baseApp.components.crystalLigand.color, '#d97706');
const pocketApp = mergeRepresentationsIntoAppearance(baseApp, VIEW_SHORTCUTS['pocket-focus']);
assert.equal(pocketApp.components.cartoon.visible, false);
assert.equal(pocketApp.components.surface.visible, false);
assert.equal(pocketApp.components.pocket.visible, true);
assert.equal(pocketApp.components.ligand.visible, true);
assert.equal(pocketApp.components.crystalLigand.visible, true);
assert.equal(pocketApp.components.hbonds.visible, true);
assert.equal(pocketApp.components.metals.visible, true);

// Applying preset with applyVisibility: false preserves Pocket Focus visibility!
const styledKeepVis = applyStylePresetToAppearance(pocketApp, 'waxy-sss', { applyVisibility: false });
assert.equal(styledKeepVis.presetId, 'waxy-sss');
assert.equal(styledKeepVis.components.cartoon.visible, false);
assert.equal(styledKeepVis.components.surface.visible, false);
assert.equal(styledKeepVis.components.pocket.visible, true);
assert.equal(styledKeepVis.components.ligand.material, 'polished-metal');

// Applying preset with applyVisibility: true overrides visibility
const styledOverrideVis = applyStylePresetToAppearance(pocketApp, 'waxy-sss', { applyVisibility: true });
assert.equal(styledOverrideVis.components.cartoon.visible, true);
assert.equal(styledOverrideVis.components.surface.visible, true);

const repsRoundTrip = extractRepresentationsFromAppearance(pocketApp);
assert.equal(repsRoundTrip.pocketSticks, true);
assert.equal(repsRoundTrip.cartoon, false);
assert.equal(repsRoundTrip.crystalLigand, true);
assert.equal(normalizeSceneAppearance({ lighting: 'bad' }).lighting, 'light-lab');
assert.equal(normalizeSceneAppearance({ ambientOcclusion: 2.5, castShadows: false }).ambientOcclusion, 1.0);
assert.equal(normalizeSceneAppearance({ ambientOcclusion: -1, castShadows: false }).castShadows, false);
assert.equal(baseApp.shadowStrength, 0.5);
assert.equal(normalizeSceneAppearance({ shadowStrength: 1.8 }).shadowStrength, 1.0);
assert.equal(normalizeSceneAppearance({ shadowStrength: -0.4 }).shadowStrength, 0.0);
const strongShadowBase = normalizeSceneAppearance({ ...baseApp, lighting: 'sculpted-studio', shadowStrength: 0.85 });
assert.equal(applyStylePresetToAppearance(strongShadowBase, 'waxy-sss').shadowStrength, 0.85);
assert.equal(applySssSurfacePresetToAppearance(strongShadowBase, 'translucent-honey-gel').shadowStrength, 0.85);
const icePreset = resolveMaterialSubPreset('frosted-glass', 'optical-ice-crystal');
assert.equal(icePreset.roughness, 0.02);
assert.equal(icePreset.opacity, 1.0);
assert.equal(icePreset.materialProfile.ior, 1.31);
assert.equal(icePreset.materialProfile.thickness, 0.0);
assert.equal(icePreset.materialProfile.fresnelFalloff, 0.84);
assert.equal(icePreset.materialProfile.dispersion, 0.28);
assert.equal(
  normalizeSceneAppearance({
    components: {
      surface: {
        material: 'frosted-glass',
        materialProfile: { ior: 3.9, fresnelFalloff: 1.5, thickness: -2, dispersion: 5.0 },
      },
    },
  }).components.surface.materialProfile.ior,
  2.4
);

// Independent crystalLigand vs ligand selection, style, color & material merging
assert.deepEqual(
  CRYSTAL_LIGAND_STYLE_OPTIONS.map((o) => o.id),
  ['sticks', 'full-sticks', 'ball-and-stick', 'spacefill', 'wire']
);
const dualLigMerged = mergeRepresentationsIntoAppearance(baseApp, {
  ligand: false,
  crystalLigand: true,
  crystalLigandStyle: 'ball-and-stick',
  ligandColor: '#2563eb',
  ligandColorMode: 'uniform',
  ligandMaterial: 'polished-metal',
  crystalLigandColor: '#f59e0b',
  crystalLigandColorMode: 'cpk',
  crystalLigandMaterial: 'matte-clay',
});
assert.equal(dualLigMerged.components.ligand.visible, false);
assert.equal(dualLigMerged.components.ligand.color, '#2563eb');
assert.equal(dualLigMerged.components.ligand.colorMode, 'uniform');
assert.equal(dualLigMerged.components.ligand.material, 'polished-metal');
assert.equal(dualLigMerged.components.ligand.metalness, 0.96);
assert.equal(dualLigMerged.components.crystalLigand.visible, true);
assert.equal(dualLigMerged.crystalLigandStyle, 'ball-and-stick');
assert.equal(dualLigMerged.components.crystalLigand.color, '#f59e0b');
assert.equal(dualLigMerged.components.crystalLigand.colorMode, 'cpk');
assert.equal(dualLigMerged.components.crystalLigand.material, 'matte-clay');
assert.equal(dualLigMerged.components.crystalLigand.roughness, 0.78);

const dualPatchSnake = mergeRepresentationsIntoAppearance(dualLigMerged, {
  crystal_overlay: false,
  crystal_ligand_style: 'spacefill',
  components: {
    crystalLigand: { material: 'frosted-glass', roughness: 0.25 },
  },
});
assert.equal(dualPatchSnake.components.crystalLigand.visible, false);
assert.equal(dualPatchSnake.crystalLigandStyle, 'spacefill');
assert.equal(dualPatchSnake.components.crystalLigand.material, 'frosted-glass');
assert.equal(dualPatchSnake.components.crystalLigand.roughness, 0.25);

// Molecular Surface & SASA appearance settings
assert.equal(SURFACE_MODE_OPTIONS.length, 3);
assert.equal(SURFACE_QUALITY_OPTIONS.length, 4);
assert.ok(SCENE_COMPONENT_META.surface.allowColorModes.includes('sasa'));
assert.equal(baseApp.surfaceMode, 'ses');
assert.equal(baseApp.surfaceQuality, 'high');
assert.equal(baseApp.surfaceSmoothness, 6);
assert.equal(baseApp.surfaceProbeRadius, 1.4);
assert.deepEqual(resolveSurfaceQualitySpec('high').molstarProbePositions, 60);
assert.deepEqual(resolveSurfaceQualitySpec('pub').resolution, 0.22);
assert.equal(resolveSurfaceQualitySpec('invalid').id, 'high');
const clampedSurf = normalizeSceneAppearance({ surfaceProbeRadius: 9, surfaceMode: 'bad', surfaceQuality: 'bad', surfaceSmoothness: 99 });
assert.equal(clampedSurf.surfaceMode, 'ses');
assert.equal(clampedSurf.surfaceQuality, 'high');
assert.equal(clampedSurf.surfaceSmoothness, 10);
assert.equal(clampedSurf.surfaceProbeRadius, 2.0);
assert.equal(normalizeSceneAppearance({ surfaceSmoothness: -2 }).surfaceSmoothness, 0);
const ultraSurf = normalizeSceneAppearance({ surfaceMode: 'vdw', surfaceQuality: 'ultra', surfaceProbeRadius: 0.2 });
assert.equal(ultraSurf.surfaceMode, 'vdw');
assert.equal(ultraSurf.surfaceQuality, 'ultra');
assert.equal(ultraSurf.surfaceProbeRadius, 0.8);
assert.equal(normalizeSceneAppearance({ surfaceQuality: 'pub' }).surfaceQuality, 'pub');
assert.equal(normalizeSceneAppearance({ surfaceQuality: 'fast' }).surfaceQuality, 'fast');

// 9. Ligand representation modes & polarity color ramp
assert.deepEqual(
  LIGAND_STYLE_OPTIONS.map((o) => o.id),
  ['sticks', 'ball-and-stick', 'spacefill', 'surface', 'wire']
);
assert.deepEqual(LIGAND_SURFACE_MODE_OPTIONS.map((o) => o.id), ['ses', 'vdw']);
assert.deepEqual(LIGAND_SURFACE_COLOR_OPTIONS.map((o) => o.id), ['polarity', 'uniform']);
assert.equal(LIGAND_STYLE_OPTIONS.find((o) => o.id === 'surface').label, 'Surface');
assert.equal(baseApp.ligandStyle, 'ball-and-stick');
assert.equal(baseApp.ligandSurfaceMode, 'ses');
assert.equal(baseApp.ligandSurfaceColorMode, 'polarity');
assert.equal(baseApp.ligandSurfaceOpacity, 1.0);

const clampedLig = normalizeSceneAppearance({
  ligandStyle: 'bad',
  ligandSurfaceMode: 'sas',
  ligandSurfaceColorMode: 'invalid',
  ligandSurfaceOpacity: 1.5,
});
assert.equal(clampedLig.ligandStyle, 'ball-and-stick');
assert.equal(clampedLig.ligandSurfaceMode, 'ses');
assert.equal(clampedLig.ligandSurfaceColorMode, 'polarity');
assert.equal(clampedLig.ligandSurfaceOpacity, 1.0);
assert.equal(normalizeSceneAppearance({ ligandSurfaceOpacity: 0.01 }).ligandSurfaceOpacity, 0.10);

const mergedLigCamel = mergeRepresentationsIntoAppearance(baseApp, {
  ligandStyle: 'sticks',
  ligandSurfaceMode: 'vdw',
  ligandSurfaceColorMode: 'uniform',
  ligandSurfaceOpacity: 0.42,
});
assert.equal(mergedLigCamel.ligandStyle, 'sticks');
assert.equal(mergedLigCamel.ligandSurfaceMode, 'vdw');
assert.equal(mergedLigCamel.ligandSurfaceColorMode, 'uniform');
assert.equal(mergedLigCamel.ligandSurfaceOpacity, 0.42);

const mergedLigSnake = mergeRepresentationsIntoAppearance(baseApp, {
  ligand_style: 'surface',
  ligand_surface_mode: 'ses',
  ligand_surface_color_mode: 'polarity',
  ligand_surface_opacity: 0.30,
});
assert.equal(mergedLigSnake.ligandStyle, 'surface');
assert.equal(mergedLigSnake.ligandSurfaceMode, 'ses');
assert.equal(mergedLigSnake.ligandSurfaceColorMode, 'polarity');
assert.equal(mergedLigSnake.ligandSurfaceOpacity, 0.30);

const presetKeepLigStyle = applyStylePresetToAppearance(mergedLigCamel, 'waxy-sss');
assert.equal(presetKeepLigStyle.ligandStyle, 'sticks');
assert.equal(presetKeepLigStyle.ligandSurfaceMode, 'vdw');

// Selecting 'active-scene' preserves customized component colors/materials & restores snapshot when switching back
const activeSceneKept = applyStylePresetToAppearance(dualLigMerged, 'active-scene', {
  applyVisibility: false,
});
assert.equal(activeSceneKept.presetId, 'active-scene');
assert.equal(activeSceneKept.components.ligand.visible, false);
assert.equal(activeSceneKept.components.ligand.color, '#2563eb');
assert.equal(activeSceneKept.components.ligand.material, 'polished-metal');
assert.equal(activeSceneKept.components.crystalLigand.visible, true);
assert.equal(activeSceneKept.components.crystalLigand.color, '#f59e0b');
assert.equal(activeSceneKept.components.crystalLigand.colorMode, 'cpk');
assert.equal(activeSceneKept.components.crystalLigand.material, 'matte-clay');
assert.equal(activeSceneKept.crystalLigandStyle, 'ball-and-stick');

const waxyThenActive = applyStylePresetToAppearance(
  applyStylePresetToAppearance(dualLigMerged, 'waxy-sss', { applyVisibility: false }),
  'active-scene',
  { applyVisibility: false, activeSceneSnapshot: dualLigMerged }
);
assert.equal(waxyThenActive.presetId, 'active-scene');
assert.equal(waxyThenActive.components.ligand.visible, false);
assert.equal(waxyThenActive.components.ligand.color, '#2563eb');
assert.equal(waxyThenActive.components.ligand.material, 'polished-metal');
assert.equal(waxyThenActive.components.crystalLigand.visible, true);
assert.equal(waxyThenActive.components.crystalLigand.color, '#f59e0b');
assert.equal(waxyThenActive.components.crystalLigand.material, 'matte-clay');

assert.deepEqual(sampleLigandPolarityRgb(0.0), [220, 38, 38]);
assert.deepEqual(sampleLigandPolarityRgb(0.5), [221, 228, 238]);
assert.deepEqual(sampleLigandPolarityRgb(1.0), [37, 99, 235]);
assert.equal(sampleLigandPolarityHex(0.0), '#dc2626');
assert.equal(sampleLigandPolarityHex(0.5), '#dde4ee');
assert.equal(sampleLigandPolarityHex(1.0), '#2563eb');

// ViewOptics canonical normalization, Front+Back Depth Fog, and SceneAppearance merging
const defVo = createDefaultViewOptics();
assert.equal(defVo.projection, 'perspective');
assert.equal(defVo.slabEnabled, false);
assert.equal(defVo.sliceMode, 'none');
assert.equal(defVo.fogEnabled, false);

const normVo = normalizeViewOptics({
  projection: 'ORTHO',
  fov_deg: 200,
  ortho_scale: 2,
  slab_enabled: true,
  slab_near_offset: 15,
  slab_far_offset: 10,
  fog_enabled: true,
  fog_front_intensity: 0.4,
  fog_back_intensity: 0.8,
  fog_clear_half_width: 6,
  focus_offset: 2,
  dof_enabled: true,
  dof_fstop: 0.2,
  slice_mode: 'view-slab',
  slice_offset: -5,
  slice_thickness: 12,
  slice_invert: true,
  slice_affect_atoms: true,
});
assert.equal(normVo.projection, 'orthographic');
assert.equal(normVo.fovDeg, 120);
assert.equal(normVo.orthoScale, 6);
assert.equal(normVo.slabEnabled, true);
assert.equal(normVo.slabNearOffset, 15);
assert.equal(normVo.slabFarOffset, 16.5, 'far slab must remain >= near + 1.5');
assert.equal(normVo.dofFStop, 0.7);
assert.equal(normVo.sliceMode, 'view-slab');
assert.equal(normVo.sliceInvert, true);
assert.equal(normVo.sliceAffectAtoms, true);

// evaluateFrontBackFogFactor: 0 inside clear focus band, smooth ramp in both front & back zones
assert.equal(
  evaluateFrontBackFogFactor(42, {
    focusDepth: 42,
    clearHalfWidth: 6,
    nearDepth: 20,
    farDepth: 70,
    frontIntensity: 0.5,
    backIntensity: 0.8,
  }),
  0
);
const frontMidFog = evaluateFrontBackFogFactor(28, {
  focusDepth: 42,
  clearHalfWidth: 6,
  nearDepth: 20,
  farDepth: 70,
  frontIntensity: 0.5,
  backIntensity: 0.8,
});
assert.ok(frontMidFog > 0 && frontMidFog < 0.5, `expected monotonic front fog factor, got ${frontMidFog}`);
const nearEdgeFog = evaluateFrontBackFogFactor(20, {
  focusDepth: 42,
  clearHalfWidth: 6,
  nearDepth: 20,
  farDepth: 70,
  frontIntensity: 0.5,
  backIntensity: 0.8,
});
assert.ok(Math.abs(nearEdgeFog - 0.5) < 1e-6);
const farEdgeFog = evaluateFrontBackFogFactor(70, {
  focusDepth: 42,
  clearHalfWidth: 6,
  nearDepth: 20,
  farDepth: 70,
  frontIntensity: 0.5,
  backIntensity: 0.8,
});
assert.ok(Math.abs(farEdgeFog - 0.8) < 1e-6);

const appWithOptics = mergeRepresentationsIntoAppearance(baseApp, {
  viewOptics: { projection: 'orthographic', slabEnabled: true, sliceMode: 'view-plane' },
});
assert.equal(appWithOptics.viewOptics.projection, 'orthographic');
assert.equal(appWithOptics.viewOptics.slabEnabled, true);
assert.equal(appWithOptics.viewOptics.sliceMode, 'view-plane');

const presetPreservedOptics = applyStylePresetToAppearance(appWithOptics, 'waxy-sss', {
  applyVisibility: false,
});
assert.equal(presetPreservedOptics.viewOptics.projection, 'orthographic');
assert.equal(presetPreservedOptics.viewOptics.sliceMode, 'view-plane');

// Residue selection & override helpers + resolveResidueLabels hidden filter
assert.ok(Array.isArray(RESIDUE_HIGHLIGHT_PALETTE) && RESIDUE_HIGHLIGHT_PALETTE.length >= 6);
assert.deepEqual(parseResidueKey(' b:25 '), { chain: 'B', resSeq: 25, insCode: '' });
assert.deepEqual(parseResidueKey('a:25A'), { chain: 'A', resSeq: 25, insCode: 'A' });
assert.equal(parseResidueKey('not-a-key'), null);
assert.equal(normalizeResidueKey(' a:48 '), 'A:48');
assert.equal(normalizeResidueKey('a:48_b'), 'A:48_B');
assert.equal(normalizeResidueKey('A:ASP25'), 'A:25');
assert.equal(normalizeResidueKey('ASP A:25'), 'A:25');
assert.equal(normalizeResidueKey('A:D25'), 'A:25');
assert.equal(normalizeResidueKey('bad'), null);

const roNorm = normalizeResidueOverrides({
  hidden: ['b:50', 'A:25', 'a:25'],
  sticks: ['A:48', 'A:ASP25'],
  hidden_sticks: ['A:48', 'B:25'],
  colors: { ' a:25 ': '#E11D48', 'ASP B:50': '#ef4444', 'B:10': 'badhex' },
});
assert.deepEqual(roNorm.hidden, ['A:25', 'B:50']);
assert.deepEqual(roNorm.sticks, ['A:25', 'A:48']);
assert.deepEqual(roNorm.hiddenSticks, ['B:25'], 'sticks entry takes precedence over hidden_sticks');
assert.deepEqual(roNorm.colors, { 'A:25': '#e11d48', 'B:50': '#ef4444' });

const seqForLabels = {
  chains: [
    {
      chain_id: 'A',
      residues: [
        { chain: 'A', res_seq: 25, res_name: 'ASP', code1: 'D', ca_coords: [1, 2, 3], is_pocket: true },
      ],
    },
    {
      chain_id: 'B',
      residues: [
        { chain: 'B', res_seq: 25, res_name: 'ASP', code1: 'D', ca_coords: [4, 5, 6], is_pocket: true },
      ],
    },
  ],
};
assert.equal(resolveResidueLabels(seqForLabels, [], { scope: 'pocket' }).length, 2);
const filteredLabels = resolveResidueLabels(seqForLabels, [], {
  scope: 'pocket',
  hiddenResidues: ['A:25'],
});
assert.deepEqual(filteredLabels.map((l) => l.key), ['B:25']);

const appWithOverrides = mergeRepresentationsIntoAppearance(baseApp, {
  residueOverrides: roNorm,
});
assert.deepEqual(appWithOverrides.residueOverrides, roNorm);
const presetWithOverrides = applyStylePresetToAppearance(appWithOverrides, 'waxy-sss', {
  applyVisibility: false,
});
assert.deepEqual(presetWithOverrides.residueOverrides, roNorm);

const defaultRo = createDefaultResidueOverrides();
assert.deepEqual(defaultRo, { hidden: [], sticks: [], hiddenSticks: [], colors: {} });

// Bookmark camera snapshot normalization & malformed rejection
assert.equal(normalizeBookmarkCameraSnapshot(null), null);
assert.equal(normalizeBookmarkCameraSnapshot([1, 2, 3]), null);
assert.equal(normalizeBookmarkCameraSnapshot({ position: [1, 2], target: [0, 0, 0] }), null);
assert.equal(normalizeBookmarkCameraSnapshot({ position: [1, NaN, 3], target: [0, 0, 0] }), null);
const normCam = normalizeBookmarkCameraSnapshot({
  position: [-0.95, 0.04, 37.79],
  target: [-0.95, 0.04, 0.64],
  up: [0, 2, 0],
  fov_deg: 200,
  ortho_scale: 2,
  projection: 'ORTHO',
});
assert.deepEqual(normCam, {
  position: [-0.95, 0.04, 37.79],
  target: [-0.95, 0.04, 0.64],
  up: [0, 1, 0],
  projection: 'orthographic',
  fovDeg: 120,
  orthoScale: 4,
});

// Bookmark SceneAppearance resolution: full scene_appearance + overlays + legacy preset fallback
const customSurfaceBookmarkApp = resolveSceneAppearanceFromBookmark(baseApp, {
  studio_preset: 'active-scene',
  scene_appearance: {
    presetId: 'active-scene',
    surfaceMode: 'ses',
    surfaceQuality: 'high',
    surfaceSmoothness: 4,
    components: {
      cartoon: { visible: false },
      surface: {
        visible: true,
        material: 'satin-studio',
        colorMode: 'uniform',
        color: '#8b949e',
      },
    },
  },
  view_optics: {
    sliceMode: 'view-plane',
    fogEnabled: true,
    fogFrontIntensity: 0.55,
    fogBackIntensity: 0.85,
    fogClearHalfWidth: 3.5,
  },
  residue_overrides: roNorm,
});
assert.equal(customSurfaceBookmarkApp.presetId, 'active-scene');
assert.equal(customSurfaceBookmarkApp.components.cartoon.visible, false);
assert.equal(customSurfaceBookmarkApp.components.surface.visible, true);
assert.equal(customSurfaceBookmarkApp.components.surface.material, 'satin-studio');
assert.equal(customSurfaceBookmarkApp.components.surface.colorMode, 'uniform');
assert.equal(customSurfaceBookmarkApp.components.surface.color, '#8b949e');
assert.equal(customSurfaceBookmarkApp.surfaceSmoothness, 4);
assert.equal(customSurfaceBookmarkApp.viewOptics.sliceMode, 'view-plane');
assert.equal(customSurfaceBookmarkApp.viewOptics.fogEnabled, true);
assert.deepEqual(customSurfaceBookmarkApp.residueOverrides, roNorm);

const legacyPubApp = resolveSceneAppearanceFromBookmark(baseApp, {
  studio_preset: 'pocket-publication',
  view_optics: { fogEnabled: true, sliceMode: 'view-plane' },
});
assert.equal(legacyPubApp.presetId, 'pocket-publication');
assert.equal(legacyPubApp.components.cartoon.visible, false);
assert.equal(legacyPubApp.components.surface.visible, false);
assert.equal(legacyPubApp.viewOptics.fogEnabled, true);

const legacyActiveApp = resolveSceneAppearanceFromBookmark(dualLigMerged, {
  studio_preset: 'active-scene',
});
assert.equal(legacyActiveApp.presetId, 'active-scene');
assert.equal(legacyActiveApp.components.ligand.visible, false);

// Cartoon quality & smoothness options and normalization
assert.deepEqual(CARTOON_QUALITY_OPTIONS.map((q) => q.id), ['fast', 'high', 'ultra', 'pub']);
assert.equal(baseApp.cartoonQuality, 'high');
assert.equal(baseApp.cartoonSmoothness, 5);
const customCartApp = normalizeSceneAppearance({ cartoonQuality: 'pub', cartoonSmoothness: 14 });
assert.equal(customCartApp.cartoonQuality, 'pub');
assert.equal(customCartApp.cartoonSmoothness, 10);
assert.equal(normalizeSceneAppearance({ cartoonQuality: 'unknown', cartoonSmoothness: -3 }).cartoonQuality, 'high');
assert.equal(normalizeSceneAppearance({ cartoonQuality: 'unknown', cartoonSmoothness: -3 }).cartoonSmoothness, 0);

// Manual 3-Point Light Rig schema, spherical math, templates & lighting preservation
assert.deepEqual(STUDIO_LIGHT_SLOT_META.map((s) => s.id), ['key', 'rim', 'fill']);
assert.deepEqual(
  STUDIO_LIGHT_RIG_TEMPLATES.map((t) => t.id),
  ['preset', 'rembrandt', 'top-editorial', 'backlit-glass']
);
assert.equal(baseApp.lightRig.enabled, false);
assert.equal(baseApp.lightRig.template, 'preset');
assert.equal(baseApp.lightRig.lights.length, 3);

// Spherical <-> studioPos round-trip across front, rim, and low-elevation quadrants
for (const samplePos of [
  [30, 32, 16],
  [-22, 18, -32],
  [-20, -14, -26],
  [0, 44, 12],
]) {
  const sph = studioPosToSpherical(samplePos);
  const back = sphericalToStudioPos(sph);
  assertNearVec3(back, samplePos, 0.4, `spherical roundtrip ${JSON.stringify(samplePos)}`);
}
// Azimuth 0 = front (+forward toward camera), +90 = +right, 180 = back (-forward)
assert.ok(sphericalToStudioPos({ azimuthDeg: 0, elevationDeg: 0, distance: 1.0 })[2] > 45);
assert.ok(sphericalToStudioPos({ azimuthDeg: 90, elevationDeg: 0, distance: 1.0 })[0] > 45);
assert.ok(sphericalToStudioPos({ azimuthDeg: 180, elevationDeg: 0, distance: 1.0 })[2] < -45);

// Blackbody Kelvin tint approximation
const warmHex = kelvinToHex(2800);
const coolHex = kelvinToHex(9500);
assert.match(warmHex, /^#[0-9a-f]{6}$/);
assert.match(coolHex, /^#[0-9a-f]{6}$/);
assert.ok(parseInt(warmHex.slice(1, 3), 16) > parseInt(warmHex.slice(5, 7), 16), '2800K must be warm (R > B)');
assert.ok(parseInt(coolHex.slice(5, 7), 16) > parseInt(coolHex.slice(1, 3), 16), '9500K must be cool (B > R)');

// Templates & clamping
const backlitRig = applyLightRigTemplate('backlit-glass', 'sculpted-studio');
assert.equal(backlitRig.enabled, true);
assert.equal(backlitRig.template, 'backlit-glass');
assert.ok(backlitRig.lights[1].intensity > 1.5, 'Backlit Glass should boost rim backlight');

const clampedRig = normalizeLightRig({
  enabled: true,
  template: 'custom',
  lights: [
    { azimuthDeg: 540, elevationDeg: 140, distance: 9.0, intensity: 12.0, size: 0.05, color: '#ABCDEF', enabled: true },
    { azimuthDeg: -270, elevationDeg: -120, distance: 0.1, intensity: -3.0, size: 9.0, color: 'bad', enabled: false },
  ],
});
assert.equal(clampedRig.lights[0].azimuthDeg, 180);
assert.equal(clampedRig.lights[0].elevationDeg, 85);
assert.equal(clampedRig.lights[0].distance, 2.0);
assert.equal(clampedRig.lights[0].intensity, 3.0);
assert.equal(clampedRig.lights[0].size, 0.35);
assert.equal(clampedRig.lights[0].color, '#abcdef');
assert.equal(clampedRig.lights[1].azimuthDeg, 90);
assert.equal(clampedRig.lights[1].elevationDeg, -75);
assert.equal(clampedRig.lights[1].distance, 0.55);
assert.equal(clampedRig.lights[1].intensity, 0.0);
assert.equal(clampedRig.lights[1].size, 2.5);
assert.equal(clampedRig.lights[1].enabled, false);

// Style & SSS presets preserve manual lightRig by default (`preserveLighting: true`)
const appWithManualRig = normalizeSceneAppearance({
  ...baseApp,
  lighting: 'warm-studio',
  lightRig: applyLightRigTemplate('rembrandt', 'warm-studio'),
});
const afterStyleKeep = applyStylePresetToAppearance(appWithManualRig, 'frosted-glass');
assert.equal(afterStyleKeep.lightRig.enabled, true);
assert.equal(afterStyleKeep.lightRig.template, 'rembrandt');
const afterSssKeep = applySssSurfacePresetToAppearance(appWithManualRig, 'celadon-jade');
assert.equal(afterSssKeep.lightRig.enabled, true);
assert.equal(afterSssKeep.lightRig.template, 'rembrandt');
const afterStyleReset = applyStylePresetToAppearance(appWithManualRig, 'frosted-glass', { preserveLighting: false });
assert.equal(afterStyleReset.lightRig.enabled, false);
assert.equal(afterStyleReset.lightRig.template, 'preset');
assert.equal(createDefaultLightRig('dark-jewel').lights.length, 3);

console.log('PASS @kite-studio/scene unit suite (2HYY + 3HTB centroids, camera transforms, GridBox bounds, labels & appearance)');
