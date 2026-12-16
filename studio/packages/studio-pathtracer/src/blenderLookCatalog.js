/**
 * Single authoritative LookRecipe & Blender-native Shader Catalog shared by
 * KITE Mini Blender Studio, the WebGL2 framing viewport, and `kite_blender_bridge.py`.
 */

export const BLENDER_COMPONENTS = Object.freeze([
  { id: 'surface', label: 'Protein Surface', shortLabel: 'Surface', defaultColorSource: 'scene' },
  { id: 'cartoon', label: 'Protein Cartoon', shortLabel: 'Cartoon', defaultColorSource: 'scene' },
  { id: 'pocket', label: 'Pocket Residues', shortLabel: 'Pocket', defaultColorSource: 'scene' },
  { id: 'ligand', label: 'Ligand', shortLabel: 'Ligand', defaultColorSource: 'scene' },
  { id: 'crystalLigand', label: 'Crystal Ligand', shortLabel: 'Crystal Ref', defaultColorSource: 'scene' },
  { id: 'hbonds', label: 'H-Bonds', shortLabel: 'H-Bonds', defaultColorSource: 'solid' },
  { id: 'metals', label: 'Metals & Cofactors', shortLabel: 'Metals', defaultColorSource: 'scene' },
]);

function makeFallbackSwatchDataUri(baseHex, accentHex, mode = 'matte') {
  const glassNote =
    mode === 'glass'
      ? `<circle cx="32" cy="32" r="24" fill="none" stroke="${accentHex}" stroke-width="2.5" opacity="0.85"/>`
      : '';
  const glowNote =
    mode === 'glow'
      ? `<circle cx="32" cy="32" r="26" fill="none" stroke="${accentHex}" stroke-width="4" opacity="0.55"/>`
      : '';
  const specOp = mode === 'matte' ? '0.18' : mode === 'metal' ? '0.92' : '0.68';
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><radialGradient id="g" cx="35%" cy="30%" r="65%"><stop offset="0%" stop-color="#ffffff" stop-opacity="${specOp}"/><stop offset="45%" stop-color="${baseHex}"/><stop offset="100%" stop-color="${accentHex}"/></radialGradient></defs><rect width="64" height="64" rx="10" fill="#232832"/>${glowNote}<circle cx="32" cy="32" r="22" fill="url(#g)"/>${glassNote}</svg>`;
  return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`;
}

export const BLENDER_MATERIALS = Object.freeze([
  {
    id: 'matte_clay',
    label: 'Matte Clay',
    subtitle: 'AO cavity figure look',
    characterKey: 'cavity_ao',
    characterLabel: 'Cavity AO',
    characterMin: 0,
    characterMax: 1,
    characterStep: 0.05,
    characterUnit: '',
    swatchUrl: './swatches/matte_clay.png',
    swatchFallback: makeFallbackSwatchDataUri('#d8e2ee', '#64748b', 'matte'),
    defaults: {
      roughness: 0.78,
      opacity: 1.0,
      cavity_ao: 0.45,
      ao_distance_angstrom: 4.5,
      metallic: 0.0,
      ior: 1.45,
      specular_ior_level: 0.35,
      coat_weight: 0.0,
      coat_roughness: 0.15,
      sheen_weight: 0.12,
      anisotropic: 0.0,
      anisotropic_rotation: 0.0,
      sss_weight: 0.0,
      sss_depth_angstrom: 1.5,
      sss_radius: [1.0, 0.45, 0.3],
      transmission_weight: 0.0,
      volume_density: 0.0,
      volume_color_hex: '#d8e8f8',
      bump_strength: 0.0,
      bump_scale: 3.5,
      emission_strength: 0.0,
      ghost_rim_power: 2.2,
      shell_shadow: true,
      true_refraction: false,
    },
  },
  {
    id: 'porcelain',
    label: 'Porcelain',
    subtitle: 'Satin glazed ribbon/surface',
    characterKey: 'coat_weight',
    characterLabel: 'Coat Glaze',
    characterMin: 0,
    characterMax: 1,
    characterStep: 0.05,
    characterUnit: '',
    swatchUrl: './swatches/porcelain.png',
    swatchFallback: makeFallbackSwatchDataUri('#f1f5f9', '#475569', 'gloss'),
    defaults: {
      roughness: 0.28,
      opacity: 1.0,
      cavity_ao: 0.25,
      ao_distance_angstrom: 4.0,
      metallic: 0.0,
      ior: 1.48,
      specular_ior_level: 0.55,
      coat_weight: 0.72,
      coat_roughness: 0.08,
      sheen_weight: 0.0,
      anisotropic: 0.0,
      anisotropic_rotation: 0.0,
      sss_weight: 0.06,
      sss_depth_angstrom: 0.8,
      sss_radius: [1.0, 0.8, 0.7],
      transmission_weight: 0.0,
      volume_density: 0.0,
      volume_color_hex: '#e2e8f0',
      bump_strength: 0.0,
      bump_scale: 4.0,
      emission_strength: 0.0,
      ghost_rim_power: 2.2,
      shell_shadow: true,
      true_refraction: false,
    },
  },
  {
    id: 'glossy_enamel',
    label: 'Glossy Enamel',
    subtitle: 'Crisp ligand/pocket finish',
    characterKey: 'coat_weight',
    characterLabel: 'Varnish Coat',
    characterMin: 0,
    characterMax: 1,
    characterStep: 0.05,
    characterUnit: '',
    swatchUrl: './swatches/glossy_enamel.png',
    swatchFallback: makeFallbackSwatchDataUri('#fb923c', '#9a3412', 'gloss'),
    defaults: {
      roughness: 0.14,
      opacity: 1.0,
      cavity_ao: 0.18,
      ao_distance_angstrom: 3.0,
      metallic: 0.0,
      ior: 1.52,
      specular_ior_level: 0.65,
      coat_weight: 0.9,
      coat_roughness: 0.04,
      sheen_weight: 0.0,
      anisotropic: 0.0,
      anisotropic_rotation: 0.0,
      sss_weight: 0.0,
      sss_depth_angstrom: 0.8,
      sss_radius: [1.0, 0.6, 0.4],
      transmission_weight: 0.0,
      volume_density: 0.0,
      volume_color_hex: '#ffffff',
      bump_strength: 0.0,
      bump_scale: 4.0,
      emission_strength: 0.0,
      ghost_rim_power: 2.2,
      shell_shadow: true,
      true_refraction: false,
    },
  },
  {
    id: 'soft_wax',
    label: 'Soft Wax SSS',
    subtitle: 'Cycles Random-Walk SSS',
    characterKey: 'sss_depth_angstrom',
    characterLabel: 'SSS Depth',
    characterMin: 0.2,
    characterMax: 8.0,
    characterStep: 0.2,
    characterUnit: ' Å',
    swatchUrl: './swatches/soft_wax.png',
    swatchFallback: makeFallbackSwatchDataUri('#fed7aa', '#c2410c', 'matte'),
    defaults: {
      roughness: 0.36,
      opacity: 1.0,
      cavity_ao: 0.04,
      ao_distance_angstrom: 4.0,
      metallic: 0.0,
      ior: 1.4,
      specular_ior_level: 0.5,
      coat_weight: 0.28,
      coat_roughness: 0.16,
      sheen_weight: 0.0,
      anisotropic: 0.0,
      anisotropic_rotation: 0.0,
      sss_method: 'RANDOM_WALK',
      sss_weight: 0.92,
      sss_depth_angstrom: 3.8,
      sss_radius: [1.3, 0.44, 0.22],
      sss_anisotropy: 0.65,
      sss_ior: 1.4,
      transmission_weight: 0.0,
      volume_density: 0.0,
      volume_color_hex: '#ffedd5',
      bump_strength: 0.0,
      bump_scale: 3.5,
      emission_strength: 0.0,
      ghost_rim_power: 2.2,
      shell_shadow: true,
      true_refraction: false,
    },
  },
  {
    id: 'ghost_shell',
    label: 'Ghost Shell',
    subtitle: 'Clear core, crisp contour',
    characterKey: 'ghost_rim_power',
    characterLabel: 'Rim Falloff',
    characterMin: 0.8,
    characterMax: 5.0,
    characterStep: 0.2,
    characterUnit: '',
    swatchUrl: './swatches/ghost_shell.png',
    swatchFallback: makeFallbackSwatchDataUri('#94a3b8', '#38bdf8', 'glass'),
    defaults: {
      roughness: 0.22,
      opacity: 0.82,
      cavity_ao: 0.0,
      ao_distance_angstrom: 4.0,
      metallic: 0.0,
      ior: 1.04,
      specular_ior_level: 0.45,
      coat_weight: 0.3,
      coat_roughness: 0.1,
      sheen_weight: 0.25,
      anisotropic: 0.0,
      anisotropic_rotation: 0.0,
      sss_weight: 0.0,
      sss_depth_angstrom: 1.0,
      sss_radius: [1.0, 1.0, 1.0],
      transmission_weight: 0.0,
      volume_density: 0.0,
      volume_color_hex: '#e0f2fe',
      bump_strength: 0.0,
      bump_scale: 3.5,
      emission_strength: 0.0,
      ghost_rim_power: 2.3,
      shell_shadow: false,
      true_refraction: false,
    },
  },
  {
    id: 'glass_reveal',
    label: 'Glass Reveal',
    subtitle: 'Low-IOR optical clear pocket',
    characterKey: 'transmission_weight',
    characterLabel: 'Transmission',
    characterMin: 0.2,
    characterMax: 1.0,
    characterStep: 0.05,
    characterUnit: '',
    swatchUrl: './swatches/glass_reveal.png',
    swatchFallback: makeFallbackSwatchDataUri('#bae6fd', '#0284c7', 'glass'),
    defaults: {
      roughness: 0.14,
      opacity: 0.88,
      cavity_ao: 0.05,
      ao_distance_angstrom: 4.0,
      metallic: 0.0,
      ior: 1.03,
      specular_ior_level: 0.5,
      coat_weight: 0.45,
      coat_roughness: 0.06,
      sheen_weight: 0.0,
      anisotropic: 0.0,
      anisotropic_rotation: 0.0,
      sss_weight: 0.0,
      sss_depth_angstrom: 1.0,
      sss_radius: [1.0, 1.0, 1.0],
      transmission_weight: 0.92,
      volume_density: 0.0,
      volume_color_hex: '#bae6fd',
      bump_strength: 0.0,
      bump_scale: 4.0,
      emission_strength: 0.0,
      ghost_rim_power: 2.2,
      shell_shadow: false,
      true_refraction: false,
    },
  },
  {
    id: 'frosted_crystal',
    label: 'Frosted Crystal',
    subtitle: 'Physical glass + Volume',
    characterKey: 'volume_density',
    characterLabel: 'Vol. Density',
    characterMin: 0,
    characterMax: 1.6,
    characterStep: 0.05,
    characterUnit: '',
    swatchUrl: './swatches/frosted_crystal.png',
    swatchFallback: makeFallbackSwatchDataUri('#cffafe', '#0e7490', 'glass'),
    defaults: {
      roughness: 0.22,
      opacity: 0.94,
      cavity_ao: 0.05,
      ao_distance_angstrom: 4.0,
      metallic: 0.0,
      ior: 1.45,
      specular_ior_level: 0.6,
      coat_weight: 0.75,
      coat_roughness: 0.05,
      sheen_weight: 0.0,
      anisotropic: 0.0,
      anisotropic_rotation: 0.0,
      sss_weight: 0.0,
      sss_depth_angstrom: 1.0,
      sss_radius: [1.0, 1.0, 1.0],
      transmission_weight: 0.96,
      volume_density: 0.42,
      volume_color_hex: '#99e2ff',
      bump_strength: 0.08,
      bump_scale: 3.5,
      emission_strength: 0.0,
      ghost_rim_power: 2.2,
      shell_shadow: true,
      true_refraction: true,
    },
  },
  {
    id: 'brushed_metal',
    label: 'Brushed Metal',
    subtitle: 'Metallic anisotropic finish',
    characterKey: 'anisotropic',
    characterLabel: 'Anisotropy',
    characterMin: 0,
    characterMax: 1,
    characterStep: 0.05,
    characterUnit: '',
    swatchUrl: './swatches/brushed_metal.png',
    swatchFallback: makeFallbackSwatchDataUri('#facc15', '#854d0e', 'metal'),
    defaults: {
      roughness: 0.2,
      opacity: 1.0,
      cavity_ao: 0.15,
      ao_distance_angstrom: 3.0,
      metallic: 1.0,
      ior: 1.5,
      specular_ior_level: 0.5,
      coat_weight: 0.2,
      coat_roughness: 0.08,
      sheen_weight: 0.0,
      anisotropic: 0.55,
      anisotropic_rotation: 0.2,
      sss_weight: 0.0,
      sss_depth_angstrom: 1.0,
      sss_radius: [1.0, 1.0, 1.0],
      transmission_weight: 0.0,
      volume_density: 0.0,
      volume_color_hex: '#ffffff',
      bump_strength: 0.0,
      bump_scale: 4.0,
      emission_strength: 0.0,
      ghost_rim_power: 2.2,
      shell_shadow: true,
      true_refraction: false,
    },
  },
  {
    id: 'glow_hbond',
    label: 'Glowing Bond',
    subtitle: 'Emissive accent shader',
    characterKey: 'emission_strength',
    characterLabel: 'Glow Power',
    characterMin: 0,
    characterMax: 12,
    characterStep: 0.5,
    characterUnit: '',
    swatchUrl: './swatches/glow_hbond.png',
    swatchFallback: makeFallbackSwatchDataUri('#38bdf8', '#0284c7', 'glow'),
    defaults: {
      roughness: 0.28,
      opacity: 1.0,
      cavity_ao: 0.0,
      ao_distance_angstrom: 3.0,
      metallic: 0.0,
      ior: 1.45,
      specular_ior_level: 0.4,
      coat_weight: 0.0,
      coat_roughness: 0.1,
      sheen_weight: 0.0,
      anisotropic: 0.0,
      anisotropic_rotation: 0.0,
      sss_weight: 0.0,
      sss_depth_angstrom: 1.0,
      sss_radius: [1.0, 1.0, 1.0],
      transmission_weight: 0.0,
      volume_density: 0.0,
      volume_color_hex: '#ffffff',
      bump_strength: 0.0,
      bump_scale: 3.5,
      emission_strength: 3.6,
      emission_color_hex: null,
      ghost_rim_power: 2.2,
      shell_shadow: false,
      true_refraction: false,
    },
  },
]);

export const BLENDER_LIGHT_RIGS = Object.freeze([
  {
    id: 'soft_studio',
    label: 'Soft Studio',
    description: 'Clean uniform softboxes for scientific figures',
    defaultAzimuthDeg: 38,
    defaultElevationDeg: 42,
    keyIntensity: 4.8,
    fillRatio: 0.65,
    rimIntensity: 2.4,
    softness: 1.15,
    envStrength: 1.0,
    warmth: 0.0,
  },
  {
    id: 'three_point',
    label: 'Three-Point',
    description: 'Dramatic key/fill/rim sculpting for journal covers',
    defaultAzimuthDeg: 46,
    defaultElevationDeg: 34,
    keyIntensity: 6.2,
    fillRatio: 0.38,
    rimIntensity: 5.5,
    softness: 0.85,
    envStrength: 0.72,
    warmth: 0.15,
  },
  {
    id: 'rim_backlit',
    label: 'Rim / Backlit',
    description: 'Silhouette edge highlight for glass and ghost shells',
    defaultAzimuthDeg: 52,
    defaultElevationDeg: 28,
    keyIntensity: 4.5,
    fillRatio: 0.45,
    rimIntensity: 8.2,
    softness: 0.95,
    envStrength: 0.85,
    warmth: -0.1,
  },
  {
    id: 'top_dome',
    label: 'Top Dome',
    description: 'Overhead museum dome illumination',
    defaultAzimuthDeg: 18,
    defaultElevationDeg: 72,
    keyIntensity: 5.2,
    fillRatio: 0.78,
    rimIntensity: 1.8,
    softness: 1.45,
    envStrength: 1.15,
    warmth: 0.05,
  },
]);

export const BLENDER_AGX_LOOKS = Object.freeze([
  { id: 'AgX - Base Contrast', label: 'AgX · Base Contrast' },
  { id: 'AgX - Medium High Contrast', label: 'AgX · Medium High' },
  { id: 'AgX - Punchy', label: 'AgX · Punchy' },
  { id: 'None', label: 'AgX · Neutral (None)' },
]);

export const BLENDER_RESOLUTION_PRESETS = Object.freeze([
  { id: '1280x720', label: '1280 × 720 (HD)', width: 1280, height: 720, dpi: 150, mmWidth: null, mmHeight: null },
  { id: '1920x1080', label: '1920 × 1080 (FHD)', width: 1920, height: 1080, dpi: 300, mmWidth: null, mmHeight: null },
  { id: '2560x1440', label: '2560 × 1440 (QHD)', width: 2560, height: 1440, dpi: 300, mmWidth: null, mmHeight: null },
  { id: '3840x2160', label: '3840 × 2160 (4K UHD)', width: 3840, height: 2160, dpi: 300, mmWidth: null, mmHeight: null },
  { id: 'journal_1col', label: '1-Col Print (89 × 67 mm @ 600 DPI)', width: 2102, height: 1583, dpi: 600, mmWidth: 89, mmHeight: 67 },
  { id: 'journal_2col', label: '2-Col Print (183 × 115 mm @ 600 DPI)', width: 4323, height: 2717, dpi: 600, mmWidth: 183, mmHeight: 115 },
  { id: 'journal_cover', label: 'Cover Square (180 × 180 mm @ 300 DPI)', width: 2126, height: 2126, dpi: 300, mmWidth: 180, mmHeight: 180 },
]);

export function mmToPixels(mm, dpi = 600) {
  const cleanMm = Math.max(10, Math.min(400, Number(mm) || 89));
  const cleanDpi = Math.max(72, Math.min(1200, Number(dpi) || 600));
  return Math.max(256, Math.min(7680, Math.round((cleanMm / 25.4) * cleanDpi)));
}

export function getBlenderMaterialDef(materialId) {
  return BLENDER_MATERIALS.find((m) => m.id === materialId) || BLENDER_MATERIALS[0];
}

export function createComponentRecipe(materialId, overrides = {}) {
  const matDef = getBlenderMaterialDef(materialId);
  return {
    visible: true,
    material_id: matDef.id,
    color_source: 'scene',
    color_hex: '#0b63ce',
    saturation: 1.0,
    ...matDef.defaults,
    ...overrides,
  };
}

export const BLENDER_SCENE_PRESETS = Object.freeze([
  {
    id: 'journal_clean',
    label: 'Journal Clean',
    subtitle: 'White figure, ortho, Matte Clay + AO',
    defaultProjection: 'orthographic',
    bgMode: 'white',
    bgColorHex: '#ffffff',
    bgTopHex: '#ffffff',
    bgBottomHex: '#ffffff',
    viewTransform: 'AgX',
    agxLook: 'AgX - Base Contrast',
    exposure: 1.0,
    dofEnabled: false,
    dofBlur: 0,
    rigId: 'soft_studio',
    components: {
      surface: { visible: false, material_id: 'matte_clay', color_source: 'scene' },
      cartoon: { visible: true, material_id: 'porcelain', color_source: 'scene' },
      pocket: { visible: true, material_id: 'glossy_enamel', color_source: 'scene' },
      ligand: { visible: true, material_id: 'glossy_enamel', color_source: 'scene' },
      crystalLigand: { visible: true, material_id: 'matte_clay', color_source: 'scene' },
      hbonds: { visible: true, material_id: 'matte_clay', color_source: 'solid', color_hex: '#0f766e' },
      metals: { visible: true, material_id: 'brushed_metal', color_source: 'scene' },
    },
  },
  {
    id: 'cover_dramatic',
    label: 'Cover Dramatic',
    subtitle: 'Dark studio gradient, Punchy + DOF',
    defaultProjection: 'perspective',
    bgMode: 'gradient',
    bgColorHex: '#0f172a',
    bgTopHex: '#1d283a',
    bgBottomHex: '#090d16',
    viewTransform: 'AgX',
    agxLook: 'AgX - Punchy',
    exposure: 1.05,
    dofEnabled: true,
    dofBlur: 32,
    rigId: 'three_point',
    components: {
      surface: { visible: false, material_id: 'porcelain', color_source: 'scene' },
      cartoon: { visible: true, material_id: 'porcelain', color_source: 'scene' },
      pocket: { visible: true, material_id: 'glossy_enamel', color_source: 'scene' },
      ligand: { visible: true, material_id: 'glossy_enamel', color_source: 'scene' },
      crystalLigand: { visible: true, material_id: 'porcelain', color_source: 'scene' },
      hbonds: { visible: true, material_id: 'glow_hbond', color_source: 'solid', color_hex: '#38bdf8', emission_strength: 4.2 },
      metals: { visible: true, material_id: 'brushed_metal', color_source: 'scene', roughness: 0.1 },
    },
  },
  {
    id: 'glass_reveal',
    label: 'Glass Reveal',
    subtitle: 'Ghost/Glass shell over sharp pocket',
    defaultProjection: 'perspective',
    bgMode: 'white',
    bgColorHex: '#ffffff',
    bgTopHex: '#ffffff',
    bgBottomHex: '#ffffff',
    viewTransform: 'AgX',
    agxLook: 'AgX - Medium High Contrast',
    exposure: 1.0,
    dofEnabled: true,
    dofBlur: 20,
    rigId: 'rim_backlit',
    components: {
      surface: { visible: true, material_id: 'ghost_shell', color_source: 'scene', opacity: 0.85 },
      cartoon: { visible: true, material_id: 'porcelain', color_source: 'scene' },
      pocket: { visible: true, material_id: 'glossy_enamel', color_source: 'scene' },
      ligand: { visible: true, material_id: 'glossy_enamel', color_source: 'scene' },
      crystalLigand: { visible: true, material_id: 'brushed_metal', color_source: 'scene' },
      hbonds: { visible: true, material_id: 'glow_hbond', color_source: 'solid', color_hex: '#0284c7', emission_strength: 2.5 },
      metals: { visible: true, material_id: 'brushed_metal', color_source: 'scene' },
    },
  },
  {
    id: 'soft_wax',
    label: 'Soft Wax',
    subtitle: 'Random-Walk SSS bio-sculpture',
    defaultProjection: 'perspective',
    bgMode: 'solid',
    bgColorHex: '#faf7f2',
    bgTopHex: '#faf7f2',
    bgBottomHex: '#faf7f2',
    viewTransform: 'AgX',
    agxLook: 'AgX - Medium High Contrast',
    exposure: 1.02,
    dofEnabled: true,
    dofBlur: 26,
    rigId: 'soft_studio',
    components: {
      surface: { visible: true, material_id: 'soft_wax', color_source: 'scene', sss_depth_angstrom: 2.6 },
      cartoon: { visible: true, material_id: 'porcelain', color_source: 'scene' },
      pocket: { visible: true, material_id: 'matte_clay', color_source: 'scene' },
      ligand: { visible: true, material_id: 'glossy_enamel', color_source: 'scene' },
      crystalLigand: { visible: true, material_id: 'matte_clay', color_source: 'scene' },
      hbonds: { visible: true, material_id: 'glow_hbond', color_source: 'solid', color_hex: '#0f766e', emission_strength: 2.0 },
      metals: { visible: true, material_id: 'brushed_metal', color_source: 'scene' },
    },
  },
]);

export function createLookRecipeFromPreset(presetId = 'journal_clean') {
  const preset = BLENDER_SCENE_PRESETS.find((p) => p.id === presetId) || BLENDER_SCENE_PRESETS[0];
  const rig = BLENDER_LIGHT_RIGS.find((r) => r.id === preset.rigId) || BLENDER_LIGHT_RIGS[0];

  const components = {};
  for (const comp of BLENDER_COMPONENTS) {
    const spec = preset.components[comp.id] || {};
    components[comp.id] = createComponentRecipe(spec.material_id || 'matte_clay', {
      visible: spec.visible ?? true,
      color_source: spec.color_source ?? comp.defaultColorSource,
      ...(spec.color_hex ? { color_hex: spec.color_hex } : {}),
      ...spec,
    });
  }

  return {
    schema_version: 1,
    preset_id: preset.id,
    components,
    overrides: {},
    lighting: {
      rig_id: rig.id,
      azimuth_deg: rig.defaultAzimuthDeg,
      elevation_deg: rig.defaultElevationDeg,
      key_intensity: rig.keyIntensity,
      fill_ratio: rig.fillRatio,
      rim_intensity: rig.rimIntensity,
      softness: rig.softness,
      env_strength: rig.envStrength,
      warmth: rig.warmth,
      pinned_to_world: false,
    },
    world: {
      bg_mode: preset.bgMode,
      bg_color_hex: preset.bgColorHex,
      bg_top_hex: preset.bgTopHex,
      bg_bottom_hex: preset.bgBottomHex,
      transparent_bg: false,
      view_transform: preset.viewTransform,
      agx_look: preset.agxLook,
      exposure: preset.exposure,
    },
  };
}

/**
 * Logarithmic mapping from UI DOF Blur `[0..100]` to Cycles aperture `f-stop`.
 * `0` disables DOF; `1..100` smoothly ranges from `f/16` down to `f/0.55`,
 * normalized gently for Ångström scene distances so bokeh stays perceptible yet tasteful.
 */
export function blurToFstop(blurVal, sceneRadius = 24) {
  const b = Math.max(0, Math.min(100, Number(blurVal) || 0));
  if (b <= 0.5) return 16.0;
  const radiusFactor = Math.max(0.45, Math.min(2.4, (Number(sceneRadius) || 24) / 24));
  const fMin = 0.55 * radiusFactor;
  const fMax = 16.0 * radiusFactor;
  const t = b / 100;
  return Number((fMax * (fMin / fMax) ** t).toFixed(2));
}

/**
 * Computes Å-normalized Area Light positions, colors, and intensities from a LookRecipe rig
 * and camera/world basis `(right, up, forward, target)`.
 */
export function computeStudioLightsFromRecipe(lightingSpec = {}, basis = null, sceneRadius = 24) {
  const rig =
    BLENDER_LIGHT_RIGS.find((r) => r.id === lightingSpec?.rig_id) || BLENDER_LIGHT_RIGS[0];
  const r = Math.max(12, Math.min(400, Number(sceneRadius) || 24));
  const az = ((Number(lightingSpec?.azimuth_deg ?? rig.defaultAzimuthDeg) || 38) * Math.PI) / 180;
  const el = ((Number(lightingSpec?.elevation_deg ?? rig.defaultElevationDeg) || 42) * Math.PI) / 180;
  const softness = Math.max(0.3, Math.min(2.5, Number(lightingSpec?.softness ?? rig.softness)));
  const keyInt = Math.max(0.2, Math.min(20, Number(lightingSpec?.key_intensity ?? rig.keyIntensity)));
  const fillRatio = Math.max(0, Math.min(1.5, Number(lightingSpec?.fill_ratio ?? rig.fillRatio)));
  const rimInt = Math.max(0, Math.min(20, Number(lightingSpec?.rim_intensity ?? rig.rimIntensity)));
  const warmth = Math.max(-1, Math.min(1, Number(lightingSpec?.warmth ?? rig.warmth)));

  const right = basis?.right || [1, 0, 0];
  const up = basis?.up || [0, 1, 0];
  const forward = basis?.forward || [0, 0, 1];
  const target = basis?.target || [0, 0, 0];

  const keyLocal = [
    Math.cos(el) * Math.sin(az) * r * 1.9,
    Math.sin(el) * r * 1.9,
    Math.cos(el) * Math.cos(az) * r * 1.9,
  ];
  const fillLocal = [-keyLocal[0] * 0.95, keyLocal[1] * 0.35 + r * 0.25, r * 1.35];
  const rimLocal = [-keyLocal[0] * 0.75, keyLocal[1] * 0.55 + r * 0.45, -r * 1.85];

  const toWorld = ([lr, lu, lf]) => [
    target[0] + right[0] * lr + up[0] * lu + forward[0] * lf,
    target[1] + right[1] * lr + up[1] * lu + forward[1] * lf,
    target[2] + right[2] * lr + up[2] * lu + forward[2] * lf,
  ];

  const warmKeyHex =
    lightingSpec?.key_color_hex ||
    (warmth > 0.15 ? '#fff5ea' : warmth < -0.15 ? '#f2f7ff' : '#ffffff');
  const fillHex = lightingSpec?.fill_color_hex || (warmth > 0.15 ? '#f2f7ff' : '#eef5ff');
  const rimHex = lightingSpec?.rim_color_hex || (warmth > 0.2 ? '#ffead6' : '#eff8ff');

  const lights = [
    {
      position: toWorld(keyLocal),
      target: [target[0], target[1], target[2]],
      color_hex: warmKeyHex,
      intensity: keyInt,
      width: r * 1.1 * softness,
      height: r * 1.1 * softness,
    },
    {
      position: toWorld(fillLocal),
      target: [target[0], target[1], target[2]],
      color_hex: fillHex,
      intensity: Math.max(0.1, keyInt * fillRatio),
      width: r * 1.35 * softness,
      height: r * 1.35 * softness,
    },
    {
      position: toWorld(rimLocal),
      target: [target[0], target[1], target[2]],
      color_hex: rimHex,
      intensity: rimInt,
      width: r * 0.95 * softness,
      height: r * 0.95 * softness,
    },
  ];

  const pocketFill = Number(lightingSpec?.pocket_fill_intensity) || 0;
  if (pocketFill > 0.05) {
    lights.push({
      position: toWorld([0, r * 0.22, r * 1.65]),
      target: [target[0], target[1], target[2]],
      color_hex: lightingSpec?.pocket_fill_color_hex || '#ffffff',
      intensity: pocketFill,
      width: r * 1.15 * softness,
      height: r * 1.15 * softness,
    });
  }

  return lights;
}

/**
 * Translates a Blender-native component recipe into Three.js `MeshPhysicalMaterial` properties
 * so the WebGL2 framing viewport gives a faithful approximate look-dev preview.
 */
export function mapRecipeToViewportMaterialProps(spec = {}) {
  const id = spec.material_id || 'matte_clay';
  const roughness = Math.max(0.03, Math.min(1, Number(spec.roughness ?? 0.35)));
  const opacity = Math.max(0.05, Math.min(1, Number(spec.opacity ?? 1)));
  const metallic = Math.max(0, Math.min(1, Number(spec.metallic ?? 0)));
  const coat = Math.max(0, Math.min(1, Number(spec.coat_weight ?? 0)));
  const coatRoughness = Math.max(0.02, Math.min(1, Number(spec.coat_roughness ?? 0.08)));
  const emissionStrength = Math.max(0, Number(spec.emission_strength ?? 0));

  let transmission = 0;
  let transparent = opacity < 0.98;
  let effectiveOpacity = opacity;
  if (id === 'ghost_shell') {
    transmission = 0;
    transparent = true;
    effectiveOpacity = Math.min(0.42, opacity * 0.45);
  } else if (id === 'glass_reveal' || id === 'frosted_crystal') {
    transmission = 0;
    transparent = true;
    effectiveOpacity = id === 'glass_reveal'
      ? Math.min(0.45, opacity * 0.48)
      : Math.min(0.62, opacity * 0.66);
  }

  return {
    roughness,
    metalness: metallic,
    clearcoat: id === 'glass_reveal' || id === 'frosted_crystal' ? Math.max(coat, 0.9) : coat,
    clearcoatRoughness: coatRoughness,
    transmission,
    transparent,
    opacity: effectiveOpacity,
    depthWrite: !transparent,
    emissiveIntensity: emissionStrength > 0.01 ? Math.min(2.5, emissionStrength * 0.45) : 0,
  };
}
