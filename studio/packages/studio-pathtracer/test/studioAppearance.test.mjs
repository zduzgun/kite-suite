import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { registerHooks } from 'node:module';
import * as THREE_WEBGPU from 'three/webgpu';
import { MeshBVH, SAH } from 'three-mesh-bvh';
import { setCommonAttributes } from '../../../node_modules/three-gpu-pathtracer/src/core/utils/GeometryPreparationUtils.js';
import { createKiteBridge } from '../../bridge/src/bridge.js';
import {
  MATERIAL_TEXTURE_DEFINITIONS,
  STUDIO_STYLE_PRESETS,
  applyLightRigTemplate,
  createDefaultSceneAppearance,
  sphericalToStudioPos,
} from '@kite-studio/scene';

// oidn-webgpu uses extensionless relative imports handled by Vite; stub it in raw Node tests.
const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === 'oidn-webgpu') {
      return { shortCircuit: true, url: 'kite-mock-oidn:///oidn-webgpu' };
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url === 'kite-mock-oidn:///oidn-webgpu') {
      return { shortCircuit: true, format: 'module', source: 'export async function initUNetFromURL() {}' };
    }
    return nextLoad(url, context);
  },
});

const {
  PRESET_DEFINITIONS,
  StudioEngine,
  buildBallAndStickByElement,
  buildChainRibbonsWithOverrides,
  buildDynamicComplexConfig,
  buildLigandGeometryByElement,
  buildMolecularSurfaceGeometry,
  buildRibbonGeometry,
  buildStudioClipPlanes,
  clipBufferGeometryToSlab,
  computeBasisFromSnapshot,
  computeProteinStageMetrics,
  computeSurfaceCavityAo,
  createCanvasTextureFromDataTexture,
  createComponentMaterial,
  createLigandSurfaceMaterial,
  extractPocketAndHBonds,
  fromParsedComplex,
  getProceduralTexturePair,
  meshChunkToBufferGeometry,
  parsePDB,
  resolveStudioEnvironment,
} = await import('../src/index.js');

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const fixturesDir = path.resolve(__dirname, '../../../fixtures');

try {
  // 1. Preset definitions aligned cleanly with Active Scene first
  assert.equal(PRESET_DEFINITIONS.length, STUDIO_STYLE_PRESETS.length);
  assert.equal(PRESET_DEFINITIONS[0].id, 'active-scene');

  // 2. All 12 material / texture ("doku") definitions construct valid MeshPhysicalMaterial instances
  const baseAppearance = createDefaultSceneAppearance();
  const matKeys = Object.keys(MATERIAL_TEXTURE_DEFINITIONS);
  assert.equal(matKeys.length, 12);

  for (const matId of matKeys) {
    const def = MATERIAL_TEXTURE_DEFINITIONS[matId];
    for (const renderBackend of ['webgpu', 'webgl2']) {
      const mat = createComponentMaterial(
        {
          ...baseAppearance.components.ligand,
          material: matId,
          colorMode: 'cpk',
          color: '#d97706',
          roughness: def.defaults.roughness,
          metalness: def.defaults.metalness,
          opacity: def.defaults.opacity ?? 1.0,
          textureScale: def.defaults.textureScale ?? 1.5,
        },
        { element: 'C', componentId: 'ligand', renderBackend }
      );
      assert.ok(mat.isMaterial, `${matId} (${renderBackend}) should produce a valid Material`);
      assert.equal(mat.userData.kiteMaterialId, matId);
      if (def.textureKind) {
        assert.ok(mat.normalMap?.isTexture, `${matId} should attach normalMap`);
        assert.ok(mat.roughnessMap?.isTexture, `${matId} should attach roughnessMap`);
      }
      if (matId === 'organic-sss') {
        if (renderBackend === 'webgl2') {
          assert.equal(mat.transmission, 0);
          assert.ok(mat.sheen > 0, 'webgl2 organic-sss should use sheen approximation');
        } else {
          assert.ok(mat.transmission >= 0.4 && mat.transmission <= 1.0);
          assert.equal(mat.transparent, false);
          assert.equal(mat.opacity, 1.0);
        }
      }
      if (matId === 'frosted-glass') {
        if (renderBackend === 'webgl2') {
          assert.equal(mat.transmission, 0);
          assert.equal(mat.transparent, true);
          assert.ok(mat.opacity <= 0.4, 'webgl2 frosted-glass should keep translucent alpha');
        } else {
          assert.ok(mat.transmission >= 0.75);
        }
      }
      mat.dispose();
    }
  }

  // Oxygen uses CPK color in cpk mode, not carbon orange override
  const oxMat = createComponentMaterial(
    { ...baseAppearance.components.ligand, material: 'satin-studio', colorMode: 'cpk', color: '#d97706' },
    { element: 'O', componentId: 'ligand' }
  );
  assert.equal(oxMat.color.getHex(), 0xdc2626);
  oxMat.dispose();

  // 3. Procedural texture cache reuse across identical (kind, scale)
  const t1 = getProceduralTexturePair('grain', 2.0);
  const t2 = getProceduralTexturePair('grain', 2.0);
  const t3 = getProceduralTexturePair('brushed', 2.5);
  assert.ok(t1 && t1.normalMap === t2.normalMap && t1.roughnessMap === t2.roughnessMap);
  assert.ok(t3 && t3.normalMap !== t1.normalMap);
  assert.equal(t1.normalMap.image.width, 128);
  assert.equal(t1.normalMap.image.height, 128);

  // 4. White studio publication environment & Sculpted SSS + AO shadow studio
  const whiteEnv = resolveStudioEnvironment({ background: 'white', lighting: 'light-lab' });
  assert.equal(whiteEnv.bgColor, 0xffffff);
  assert.equal(whiteEnv.toneMapping, THREE_WEBGPU.NeutralToneMapping);
  assert.equal(whiteEnv.hdri, 'light-lab');

  const sculptedEnv = resolveStudioEnvironment({ background: 'white', lighting: 'sculpted-studio' });
  assert.equal(sculptedEnv.hdri, 'sculpted-studio');
  assert.ok(sculptedEnv.envIntensity < 0.7, 'sculpted-studio keeps ambient low enough for rich cavity AO');
  assert.ok(sculptedEnv.lights[0].w <= 12 && sculptedEnv.lights[0].intensity >= 20, 'sculpted key light casts crisp soft shadows');

  // Shadow Strength slider monotonically deepens shadows (0.0 -> 0.5 -> 1.0)
  const shSoft = resolveStudioEnvironment({ background: 'white', lighting: 'light-lab', shadowStrength: 0.0 });
  const shMid = resolveStudioEnvironment({ background: 'white', lighting: 'light-lab', shadowStrength: 0.5 });
  const shStrong = resolveStudioEnvironment({ background: 'white', lighting: 'light-lab', shadowStrength: 1.0 });
  assert.ok(shSoft.envIntensity > shMid.envIntensity && shMid.envIntensity > shStrong.envIntensity, 'higher shadowStrength lowers diffuse dome fill');
  assert.ok(shSoft.lights[0].w > shMid.lights[0].w && shMid.lights[0].w > shStrong.lights[0].w, 'higher shadowStrength tightens key light for crisper shadows');
  assert.ok(shStrong.keyFluxMult > shMid.keyFluxMult && shMid.keyFluxMult > shSoft.keyFluxMult, 'higher shadowStrength boosts directional key flux');

  // Light ceramic beige (#e5d8c5) organic-sss uses hybrid matte+SSS with warm deepened attenuation & opaque shadow casting
  const beigeSssMat = createComponentMaterial(
    { material: 'organic-sss', colorMode: 'uniform', color: '#e5d8c5', roughness: 0.56, metalness: 0, opacity: 1.0 },
    { componentId: 'surface', renderBackend: 'webgpu' }
  );
  assert.equal(beigeSssMat.transparent, false);
  assert.equal(beigeSssMat.opacity, 1.0);
  assert.ok(beigeSssMat.transmission > 0.3 && beigeSssMat.transmission < 0.7, 'beige clay SSS blends diffuse shadows with volumetric scatter');
  assert.ok(beigeSssMat.scatterStrength >= 0.85);
  assert.ok(beigeSssMat.attenuationColor.r > beigeSssMat.attenuationColor.b, 'beige clay SSS attenuation shifts warm');
  beigeSssMat.dispose();

  // Real-world materialProfile sub-preset optics propagate cleanly to WebGPU MeshPhysicalMaterial
  const silkMat = createComponentMaterial(
    {
      material: 'satin-studio',
      colorMode: 'uniform',
      color: '#5ea69b',
      roughness: 0.28,
      metalness: 0.05,
      materialProfile: { clearcoat: 0.14, clearcoatRoughness: 0.28, sheen: 0.68, sheenRoughness: 0.34 },
    },
    { componentId: 'cartoon', renderBackend: 'webgpu' }
  );
  assert.equal(silkMat.sheen, 0.68);
  assert.equal(silkMat.clearcoat, 0.14);
  silkMat.dispose();

  const quartzMat = createComponentMaterial(
    {
      material: 'frosted-glass',
      colorMode: 'uniform',
      color: '#e0f2fe',
      roughness: 0.02,
      opacity: 1.0,
      materialProfile: {
        ior: 1.31,
        transmission: 0.99,
        thickness: 0.0,
        fresnelFalloff: 0.84,
        dispersion: 0.28,
      },
    },
    { componentId: 'surface', renderBackend: 'webgpu' }
  );
  assert.equal(quartzMat.ior, 1.31);
  assert.equal(quartzMat.transmission, 0.99);
  assert.equal(quartzMat.thickness, 0.0);
  assert.equal(quartzMat.dispersion, 0.28);
  assert.equal(quartzMat.normalMap, null, 'Optical glass must stay distortion-free without bumpy procedural normalMap');
  assert.equal(quartzMat.roughnessMap, null, 'Optical glass must rely on smooth physical GGX roughness');
  assert.ok(quartzMat.specularIntensity > 1.4, 'fresnelFalloff must boost dielectric specularIntensity');
  quartzMat.dispose();

  // Auto-scaled protein stage metrics & right-click pan protein-anchored lighting invariance
  const bigMetrics = computeProteinStageMetrics({
    proteinAtoms: [
      { x: -60, y: 10, z: -20 },
      { x: 68, y: 10, z: 20 },
    ],
    ligandAtoms: [],
    metalAtoms: [],
  });
  assert.deepEqual(bigMetrics.center, [4, 10, 0]);
  assert.ok(bigMetrics.radius > 65, `Expected large protein radius > 65, got ${bigMetrics.radius}`);
  assert.ok(bigMetrics.rigScale >= 3.0, `Expected large protein rigScale >= 3.0, got ${bigMetrics.rigScale}`);
  assert.ok(bigMetrics.shadowHalf >= 88);

  const rigEng = new StudioEngine();
  rigEng.renderBackend = 'webgpu';
  rigEng.complexKey = 'BIG_TEST';
  rigEng.cachedBundles.set('BIG_TEST', { stageMetrics: bigMetrics });
  rigEng.activeMatSet = resolveStudioEnvironment({ background: 'white', lighting: 'sculpted-studio' });
  rigEng.activeLights = rigEng.activeMatSet.lights.map(() => ({
    width: 1,
    height: 1,
    position: new THREE_WEBGPU.Vector3(),
    lookTarget: null,
    lookAt(v) {
      this.lookTarget = v.clone();
    },
    updateMatrixWorld() {},
  }));
  const basisBeforePan = computeBasisFromSnapshot({
    position: [4, 10, 120],
    target: [4, 10, 0],
    up: [0, 1, 0],
  });
  rigEng._updateLightTransformsForBasis(basisBeforePan);
  const keyBefore = rigEng.activeLights[0].position.clone();
  const keyWidthBefore = rigEng.activeLights[0].width;
  assert.ok(keyWidthBefore > 20, 'Large protein should auto-scale key light aperture proportionally');

  // Simulate right-click screen-plane pan by (+28, -16, 0): camera & target shift together, view orientation unchanged
  const basisAfterPan = computeBasisFromSnapshot({
    position: [32, -6, 120],
    target: [32, -6, 0],
    up: [0, 1, 0],
  });
  rigEng._updateLightTransformsForBasis(basisAfterPan);
  assert.ok(
    rigEng.activeLights[0].position.distanceTo(keyBefore) < 1e-5,
    'Right-click pan must keep studio lights rigidly anchored to the protein center'
  );
  assert.ok(
    rigEng.activeLights[0].lookTarget.distanceTo(new THREE_WEBGPU.Vector3(4, 10, 0)) < 1e-5,
    'Lights must remain aimed at the protein center during right-click pan'
  );
  rigEng.activeLights = [];
  rigEng.dispose();

  // Cavity Ambient Occlusion darkens buried/concave pocket vertices warmly relative to exposed ridges
  const aoPositions = new Float32Array([0, 0, 0, 1, 0, 1, -1, 0, 1, 0, 1, 1]);
  const aoNormals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const aoIndices = new Uint32Array([0, 1, 2, 0, 2, 3, 0, 3, 1]);
  const aoSasa = new Float32Array([0.05, 0.9, 0.9, 0.9]);
  const aoColors = computeSurfaceCavityAo(aoPositions, aoNormals, aoIndices, aoSasa, 0.75);
  assert.ok(aoColors[0] < aoColors[3], 'buried concave vertex should be darker than exposed ridge');
  assert.ok(aoColors[0] > aoColors[2], 'warm ceramic AO tint keeps red channel warmer than blue in crevices');

  // 5. Uploaded complex dynamic config & full 5 A pocket extraction without hard 10-res cap
  const pdb2hyy = fs.readFileSync(path.join(fixturesDir, '2HYY.pdb'), 'utf8');
  const parsed2hyy = parsePDB(pdb2hyy, 'STI');
  const dynCfg = buildDynamicComplexConfig('UPLOADED_TEST', parsed2hyy);
  assert.equal(dynCfg.carveMode, 'none');
  assert.ok(dynCfg.cameraDist >= 36 && dynCfg.cameraDist <= 88);

  const { pocketAtoms, pocketResidueCount, hbondCount } = extractPocketAndHBonds(
    parsed2hyy.proteinAtoms,
    parsed2hyy.ligandAtoms,
    5.0,
    { includePocketAtoms: true, maxPocketResidues: Infinity, hbondCutoff: 3.5, maxHbonds: 16 }
  );
  assert.ok(pocketResidueCount > 10, `Expected full 5 A pocket (>10 residues), got ${pocketResidueCount}`);
  assert.ok(pocketAtoms.length > 0 && hbondCount > 0);

  // 6. fromParsedComplex handles crystal-space metals centering
  const parsedWithMetals = fromParsedComplex(
    {
      centroid: [10, 20, 30],
      protein_atoms: [],
      ligand_atoms: [],
      helices: [],
      sheets: [],
    },
    [{ elem: 'ZN', atom_name: 'ZN', res_name: 'ZN', chain: 'M', res_seq: 1, coords: [11, 22, 33] }]
  );
  assert.equal(parsedWithMetals.metalAtoms.length, 1);
  assert.ok(Math.abs(parsedWithMetals.metalAtoms[0].x - 1) < 1e-6);
  assert.ok(Math.abs(parsedWithMetals.metalAtoms[0].y - 2) < 1e-6);
  assert.ok(Math.abs(parsedWithMetals.metalAtoms[0].z - 3) < 1e-6);

  // 7. StudioEngine default WYSIWYG state & overlay label contract
  const engine = new StudioEngine();
  assert.equal(engine.presetKey, 'active-scene');
  assert.equal(engine.sceneAppearance.components.cartoon.visible, true);
  assert.equal(engine.sceneAppearance.components.surface.visible, false);
  engine.setOverlayLabels({
    residueLabels: [{ key: 'A:18', text: 'Asp18', coords: [1, 2, 3] }],
    style: 'halo',
    fontSize: 13,
    visible: true,
  });
  assert.equal(engine._overlayLabels.residueLabels.length, 1);
  assert.equal(engine._overlayLabels.residueLabels[0].text, 'Asp18');

  // 8. Indexed meshChunkToBufferGeometry, MeshBVH + setCommonAttributes & GPU budget parity
  const chunk = {
    positions: new Float32Array([0, 0, 0, 1.5, 0, 0, 0, 1.5, 0, 0, 0, 1.5]),
    normals: new Float32Array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1]),
    vertexSasa: new Float32Array([0.1, 0.4, 0.8, 0.9]),
    indices: new Uint32Array([0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2]),
  };
  for (const useSasaUv of [false, true]) {
    const geo = meshChunkToBufferGeometry(chunk, { useSasaUv });
    assert.ok(geo.index?.array instanceof Uint32Array, 'Surface geometry must keep Uint32 index buffer');
    assert.equal(geo.attributes.position.count, 4);
    assert.equal(geo.index.count, 12);
    assert.notStrictEqual(geo.index.array, chunk.indices, 'meshChunkToBufferGeometry must clone index buffer');
    geo.boundsTree = new MeshBVH(geo, { strategy: SAH, targetLeafSize: 5 });
    setCommonAttributes(geo, ['normal', 'uv', 'tangent']);
    for (const attrName of ['position', 'normal', 'uv', 'tangent']) {
      const arr = geo.attributes[attrName]?.array;
      assert.ok(arr && arr.length > 0, `Attribute ${attrName} must be populated`);
      for (let i = 0; i < arr.length; i++) {
        assert.ok(Number.isFinite(arr[i]), `${attrName}[${i}] must be finite (useSasaUv=${useSasaUv})`);
      }
    }
    geo.boundsTree = null;
    geo.dispose();
  }

  // 9. 2HYY at Publication (0.22 A) / Smoothness 10 stays indexed and well under WebGPU 128 MiB storage limit
  const pubSurfaceGeo = buildMolecularSurfaceGeometry(parsed2hyy.proteinAtoms, {
    mode: 'ses',
    probeRadius: 1.4,
    resolution: 0.22,
    smoothPasses: 10,
  });
  assert.ok(pubSurfaceGeo.index?.array instanceof Uint32Array);
  assert.ok(pubSurfaceGeo.index.count > 100000);
  const pubPos = pubSurfaceGeo.attributes.position.array;
  const pubNorm = pubSurfaceGeo.attributes.normal.array;
  for (let i = 0; i < pubPos.length; i++) {
    assert.ok(Number.isFinite(pubPos[i]) && Number.isFinite(pubNorm[i]));
  }
  const estStorageBytes = (pubSurfaceGeo.index.count + pubSurfaceGeo.attributes.position.count * 7) * 4;
  assert.ok(
    estStorageBytes < 40 * 1024 * 1024,
    `Expected indexed 0.22A 2HYY storage buffer < 40 MiB, got ${(estStorageBytes / 1048576).toFixed(2)} MiB`
  );
  pubSurfaceGeo.dispose();

  // 10. _putBundleSurfaceCache enforces LRU <= 2 and disposes evicted geometries
  const fakeBundle = { surfaceCache: new Map() };
  const disposed = [];
  const makeFakeGeo = (tag) => ({
    boundsTree: { tag },
    dispose() {
      disposed.push(tag);
    },
  });
  engine._putBundleSurfaceCache(fakeBundle, 'k1', { geometry: makeFakeGeo('g1'), metrics: null });
  engine._putBundleSurfaceCache(fakeBundle, 'k2', { geometry: makeFakeGeo('g2'), metrics: null });
  engine._putBundleSurfaceCache(fakeBundle, 'k3', { geometry: makeFakeGeo('g3'), metrics: null });
  assert.equal(fakeBundle.surfaceCache.size, 2);
  assert.equal(fakeBundle.surfaceCache.has('k1'), false);
  assert.deepEqual(disposed, ['g1']);
  engine.dispose();

  // 11. Automatic WebGL2 PBR fallback when WebGPU is absent or preferWebGL is requested
  const createMockCanvas = () => {
    const listeners = new Map();
    const docListeners = new Map();
    return {
      listeners,
      width: 640,
      height: 480,
      clientWidth: 640,
      clientHeight: 480,
      style: {},
      ownerDocument: {
        addEventListener(type, fn) {
          const list = docListeners.get(type) || [];
          list.push(fn);
          docListeners.set(type, list);
        },
        removeEventListener(type, fn) {
          const list = docListeners.get(type) || [];
          docListeners.set(
            type,
            list.filter((f) => f !== fn)
          );
        },
      },
      addEventListener(type, fn) {
        const list = listeners.get(type) || [];
        list.push(fn);
        listeners.set(type, list);
      },
      removeEventListener(type, fn) {
        const list = listeners.get(type) || [];
        listeners.set(
          type,
          list.filter((f) => f !== fn)
        );
      },
      getBoundingClientRect() {
        return { left: 0, top: 0, width: this.width, height: this.height };
      },
      toDataURL() {
        return 'data:image/png;base64,iVBORw0KGgo=';
      },
    };
  };

  const createMockWebGLRendererFactory = () => {
    let latest = null;
    const factory = () => {
      const mockGl = {
        RENDERER: 0x1f01,
        VENDOR: 0x1f00,
        MAX_TEXTURE_SIZE: 0x0d33,
        getExtension: () => null,
        getParameter: (param) => {
          if (param === 0x1f01) return 'Mesa Intel UHD (Mock)';
          if (param === 0x1f00) return 'Intel';
          if (param === 0x0d33) return 8192;
          return '';
        },
      };
      latest = {
        renderCalls: 0,
        disposed: false,
        shadowMap: { enabled: false, type: 0 },
        getContext: () => mockGl,
        setPixelRatio() {},
        setSize() {},
        render() {
          this.renderCalls += 1;
        },
        dispose() {
          this.disposed = true;
        },
      };
      return latest;
    };
    return { factory, getLatest: () => latest };
  };

  // Auto-fallback path (no navigator.gpu in Node)
  const autoCanvas = createMockCanvas();
  const autoMock = createMockWebGLRendererFactory();
  const autoEngine = new StudioEngine();
  await autoEngine.init({
    canvas: autoCanvas,
    webglRendererFactory: autoMock.factory,
    useOidn: true,
  });
  assert.equal(autoEngine.renderBackend, 'webgl2');
  assert.equal(autoEngine.pathTracer, null);
  assert.match(autoEngine.fallbackReason || '', /WebGPU/i);
  assert.equal((autoCanvas.listeners.get('webglcontextlost') || []).length, 1);
  autoEngine.dispose();
  assert.equal((autoCanvas.listeners.get('webglcontextlost') || []).length, 0);
  assert.equal(autoMock.getLatest().disposed, true);

  // Full WebGL2 StudioEngine lifecycle (load -> appearance -> camera sync -> pose -> resize -> export -> dispose)
  const wglCanvas = createMockCanvas();
  const wglMock = createMockWebGLRendererFactory();
  const wglEngine = new StudioEngine();
  const emittedStates = [];
  await wglEngine.init({
    canvas: wglCanvas,
    preferWebGL: true,
    webglRendererFactory: wglMock.factory,
    useOidn: true,
    onUpdate: (s) => emittedStates.push(s),
  });
  const rendererMock = wglMock.getLatest();
  assert.equal(wglEngine.renderBackend, 'webgl2');

  // An uploaded complex has no built-in preset metadata. Keep its selected
  // ligand and pocket geometry when the protein cartoon is disabled.
  const webBridge = createKiteBridge();
  const uploaded = await webBridge.uploadReceptor({
    filename: 'local-complex.pdb',
    content: fs.readFileSync(path.join(fixturesDir, '3HTB.pdb'), 'utf8'),
  });
  const uploadedId = uploaded.summary.id;
  const uploadedPayload = await webBridge.loadComplexPdb(uploadedId);
  await wglEngine.setComplexFromPdb(uploadedId, uploadedPayload, {
    presetKey: 'pocket-publication',
    applyPresetVisibility: true,
  });
  const pocketMeshes = wglEngine.activeSceneGroup.children;
  assert.equal(uploadedPayload.ligandRes, 'JZ4');
  assert.ok(pocketMeshes.some(({ name }) => name.startsWith('Pocket_')));
  assert.ok(wglEngine.activeLigandGroup.children.some(({ name }) => name.startsWith('Ligand_')));
  assert.ok(!pocketMeshes.some(({ name }) => name.startsWith('ProteinCartoon_')));
  assert.ok(wglEngine.getState().triangles > 0);

  // Regression: Apo (ligand-free) receptor starts with zero pocket sticks, then MUST
  // populate pocket residue sticks in Studio Render when a docked pose is applied!
  const apo3htbPdb = fs
    .readFileSync(path.join(fixturesDir, '3HTB.pdb'), 'utf8')
    .split(/\r?\n/)
    .filter((line) => !line.startsWith('HETATM'))
    .join('\n');
  await wglEngine.setComplexFromPdb('3HTB_APO', apo3htbPdb, {
    sceneAppearance: {
      ...baseAppearance,
      components: {
        ...baseAppearance.components,
        cartoon: { ...baseAppearance.components.cartoon, visible: true },
        pocket: { ...baseAppearance.components.pocket, visible: true },
        ligand: { ...baseAppearance.components.ligand, visible: true },
      },
    },
  });
  const apoBundle = wglEngine.cachedBundles.get('3HTB_APO');
  assert.ok(apoBundle, 'Expected cached apo bundle');
  assert.equal(apoBundle.pocketResidueCount, 0);
  assert.equal(
    wglEngine.activeSceneGroup.children.some((c) => c?.userData?.kiteComponent === 'pocket'),
    false,
    'Apo receptor must have no pocket meshes before docking'
  );
  const sampleProtAtom = apoBundle.parsed.proteinAtoms[0];
  assert.ok(sampleProtAtom);
  await wglEngine.setLigandPoseStatic(
    new Float32Array([
      sampleProtAtom.x + 2.6,
      sampleProtAtom.y,
      sampleProtAtom.z,
      sampleProtAtom.x + 3.9,
      sampleProtAtom.y + 0.5,
      sampleProtAtom.z,
    ]),
    -8.84,
    {
      runId: 1,
      poseId: 1,
      ligandTopology: {
        atoms: [
          { name: 'C1', elem: 'C', resName: 'LIG', chain: 'L', resSeq: 1 },
          { name: 'O1', elem: 'O', resName: 'LIG', chain: 'L', resSeq: 1 },
        ],
        bonds: [[0, 1]],
      },
    }
  );
  assert.ok(
    apoBundle.pocketResidueCount > 0,
    'Docked pose on apo receptor must populate pocketResidueCount in StudioEngine'
  );
  assert.ok(
    wglEngine.activeSceneGroup.children.some((c) => c?.userData?.kiteComponent === 'pocket'),
    'Docked pose on apo receptor must add Pocket_* meshes to activeSceneGroup'
  );

  const emptyAppearance = createDefaultSceneAppearance();
  for (const component of Object.values(emptyAppearance.components)) component.visible = false;
  await wglEngine.setSceneAppearance(emptyAppearance);
  assert.equal(wglEngine.getState().triangles, 0);
  assert.equal(wglEngine.getState().stage, 'empty');
  assert.equal(wglEngine.getState().complete, false);

  await wglEngine.setComplexFromPdb('2HYY', pdb2hyy, { sceneAppearance: baseAppearance });
  let state = wglEngine.getState();
  let diag = wglEngine.getDiagnostics();
  assert.equal(state.renderBackend, 'webgl2');
  assert.equal(state.complete, true);
  assert.equal(state.stage, 'complete');
  assert.equal(state.bvhInitMs, 0);
  assert.equal(diag.oidn.supported, false);
  assert.equal(diag.oidn.enabled, false);
  assert.ok(diag.gpu.adapterName.includes('WebGL2 Fallback'));
  assert.ok(rendererMock.renderCalls >= 1);

  const callsBeforeAppearance = rendererMock.renderCalls;
  await wglEngine.setSceneAppearance({
    ...baseAppearance,
    presetId: 'waxy-sss',
    components: {
      ...baseAppearance.components,
      surface: {
        ...baseAppearance.components.surface,
        visible: true,
        material: 'organic-sss',
      },
    },
  });
  assert.ok(rendererMock.renderCalls > callsBeforeAppearance);
  let foundSurfaceMat = null;
  wglEngine.activeSceneGroup.traverse((obj) => {
    if (obj.isMesh && obj.name === 'ProteinSurface') {
      foundSurfaceMat = obj.material;
    }
  });
  assert.ok(foundSurfaceMat, 'WebGL2 scene should include ProteinSurface mesh');
  assert.equal(foundSurfaceMat.transmission, 0);
  assert.ok(foundSurfaceMat.sheen > 0);

  const callsBeforeCam = rendererMock.renderCalls;
  await wglEngine.applyCameraSnapshot({
    position: [0, 0, 42],
    target: [0, 0, 0],
    up: [0, 1, 0],
    fovDeg: 40,
  });
  assert.ok(rendererMock.renderCalls > callsBeforeCam);
  assert.equal(wglEngine.getState().complete, true);

  const callsBeforePose = rendererMock.renderCalls;
  const poseCoords = new Float32Array(parsed2hyy.ligandAtoms.length * 3);
  for (let i = 0; i < parsed2hyy.ligandAtoms.length; i++) {
    poseCoords[i * 3] = parsed2hyy.ligandAtoms[i].x + 0.15;
    poseCoords[i * 3 + 1] = parsed2hyy.ligandAtoms[i].y;
    poseCoords[i * 3 + 2] = parsed2hyy.ligandAtoms[i].z;
  }
  await wglEngine.setLigandPoseStatic(poseCoords, -9.2, { runId: 1, poseId: 1 });
  assert.ok(rendererMock.renderCalls > callsBeforePose);
  assert.equal(wglEngine.getState().complete, true);

  const callsBeforeResize = rendererMock.renderCalls;
  wglEngine.resize(1024, 768);
  assert.ok(rendererMock.renderCalls > callsBeforeResize);

  const callsBeforePng = rendererMock.renderCalls;
  const pngUrl = wglEngine.exportPngDataUrl();
  assert.ok(pngUrl.startsWith('data:image/png;base64,'));
  assert.ok(rendererMock.renderCalls > callsBeforePng);

  // Strip texture maps before GLTFExporter test in Node where HTMLCanvasElement image serialization is unavailable
  wglEngine.activeSceneGroup.traverse((obj) => {
    if (obj.isMesh && obj.material) {
      obj.material.normalMap = null;
      obj.material.roughnessMap = null;
      obj.material.map = null;
    }
  });
  const origFileReader = globalThis.FileReader;
  if (typeof globalThis.FileReader !== 'function') {
    globalThis.FileReader = class {
      readAsArrayBuffer(blob) {
        blob.arrayBuffer().then((buf) => {
          this.result = buf;
          this.onloadend?.();
        });
      }
    };
  }
  try {
    const glbBlob = await wglEngine.exportGlbBlob();
    assert.ok(glbBlob && glbBlob.size > 0, 'WebGL2 scene should export non-empty GLB');
  } finally {
    if (origFileReader === undefined) {
      delete globalThis.FileReader;
    } else {
      globalThis.FileReader = origFileReader;
    }
  }

  assert.ok(emittedStates.length > 0 && emittedStates[emittedStates.length - 1].renderBackend === 'webgl2');

  // DataTexture -> CanvasTexture conversion during exportGlbBlob() fixes Frosted Crystal Glass / Surface export
  const origDoc = globalThis.document;
  const origOffscreen = globalThis.OffscreenCanvas;
  const origFileReaderGlb = globalThis.FileReader;
  class MockExportCanvas {
    constructor(w = 1, h = 1) {
      this.width = w;
      this.height = h;
    }
    getContext() {
      const self = this;
      return {
        fillStyle: '#000',
        fillRect() {},
        translate() {},
        scale() {},
        createImageData(w, h) {
          return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
        },
        getImageData(_x, _y, w, h) {
          return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
        },
        putImageData(imgData) {
          self._pixels = imgData?.data;
        },
        drawImage(src) {
          if (!(src instanceof MockExportCanvas)) {
            throw new TypeError('Expected Canvas/OffscreenCanvas image source in GLTFExporter');
          }
        },
      };
    }
    async convertToBlob({ type = 'image/png' } = {}) {
      return new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])], { type });
    }
  }
  try {
    delete globalThis.document;
    globalThis.OffscreenCanvas = MockExportCanvas;
    globalThis.FileReader = class {
      readAsArrayBuffer(blob) {
        blob.arrayBuffer().then((buf) => {
          this.result = buf;
          this.onloadend?.();
        });
      }
    };

    const frostedTex = getProceduralTexturePair('frosted', 1.5);
    assert.ok(frostedTex?.roughnessMap?.isDataTexture);
    const converted = createCanvasTextureFromDataTexture(frostedTex.roughnessMap);
    assert.ok(converted?.isCanvasTexture);
    assert.ok(converted.image instanceof MockExportCanvas);
    assert.equal(converted.image.width, 128);
    assert.equal(converted.image.height, 128);
    converted.dispose();

    await wglEngine.setSceneAppearance({
      ...baseAppearance,
      components: {
        ...baseAppearance.components,
        surface: {
          ...baseAppearance.components.surface,
          visible: true,
          material: 'matte-clay',
        },
      },
    });
    let origRoughMap = null;
    let origNormMap = null;
    wglEngine.activeSceneGroup.traverse((obj) => {
      if (obj.isMesh && obj.name === 'ProteinSurface') {
        origRoughMap = obj.material.roughnessMap;
        origNormMap = obj.material.normalMap;
      }
    });
    assert.ok(origRoughMap?.isDataTexture && origNormMap?.isDataTexture);

    const clayGlb = await wglEngine.exportGlbBlob();
    assert.ok(clayGlb && clayGlb.size > 100);
    const magic = new TextDecoder().decode(await clayGlb.slice(0, 4).arrayBuffer());
    assert.equal(magic, 'glTF');

    wglEngine.activeSceneGroup.traverse((obj) => {
      if (obj.isMesh && obj.name === 'ProteinSurface') {
        assert.strictEqual(obj.material.roughnessMap, origRoughMap);
        assert.strictEqual(obj.material.normalMap, origNormMap);
      }
    });

    // Optical glass ProteinSurface must stay distortion-free (no bumpy normalMap, no ceramic brown AO vertexColors)
    await wglEngine.setSceneAppearance({
      ...baseAppearance,
      components: {
        ...baseAppearance.components,
        surface: {
          ...baseAppearance.components.surface,
          visible: true,
          material: 'frosted-glass',
        },
      },
    });
    wglEngine.activeSceneGroup.traverse((obj) => {
      if (obj.isMesh && obj.name === 'ProteinSurface') {
        assert.equal(obj.material.normalMap, null);
        assert.equal(obj.material.vertexColors, false);
      }
    });

    // Independent CrystalLigand_* vs Ligand_* visibility, colors, styles, and materials
    await wglEngine.setLigandPoseStatic(poseCoords, -9.5, {
      runId: 2,
      poseId: 1,
      isRedock: true,
      showCrystalReference: true,
    });
    await wglEngine.setSceneAppearance({
      ...baseAppearance,
      ligandStyle: 'ball-and-stick',
      crystalLigandStyle: 'spacefill',
      components: {
        ...baseAppearance.components,
        ligand: {
          ...baseAppearance.components.ligand,
          visible: false,
          material: 'satin-studio',
          colorMode: 'uniform',
          color: '#10b981',
        },
        crystalLigand: {
          ...baseAppearance.components.crystalLigand,
          visible: true,
          material: 'polished-metal',
          colorMode: 'uniform',
          color: '#2563eb',
        },
      },
    });
    const ligOnlyMeshes = wglEngine.activeLigandGroup.children.filter(
      (c) => c.userData?.kiteComponent === 'ligand'
    );
    const crystOnlyMeshes = wglEngine.activeLigandGroup.children.filter(
      (c) => c.userData?.kiteComponent === 'crystalLigand'
    );
    assert.equal(ligOnlyMeshes.length, 0);
    assert.ok(crystOnlyMeshes.length > 0 && crystOnlyMeshes[0].name.startsWith('CrystalLigand_'));
    assert.equal(crystOnlyMeshes[0].material.userData.kiteMaterialId, 'polished-metal');
    assert.equal(crystOnlyMeshes[0].material.color.getHex(), 0x2563eb);

    await wglEngine.setSceneAppearance({
      ...baseAppearance,
      ligandStyle: 'sticks',
      crystalLigandStyle: 'full-sticks',
      components: {
        ...baseAppearance.components,
        ligand: {
          ...baseAppearance.components.ligand,
          visible: true,
          material: 'matte-clay',
          colorMode: 'uniform',
          color: '#d97706',
        },
        crystalLigand: {
          ...baseAppearance.components.crystalLigand,
          visible: true,
          material: 'porcelain',
          colorMode: 'uniform',
          color: '#7c3aed',
        },
      },
    });
    const bothLig = wglEngine.activeLigandGroup.children.filter(
      (c) => c.userData?.kiteComponent === 'ligand'
    );
    const bothCryst = wglEngine.activeLigandGroup.children.filter(
      (c) => c.userData?.kiteComponent === 'crystalLigand'
    );
    assert.ok(bothLig.length > 0 && bothLig[0].material.userData.kiteMaterialId === 'matte-clay');
    assert.equal(bothLig[0].material.color.getHex(), 0xd97706);
    assert.ok(bothCryst.length > 0 && bothCryst[0].material.userData.kiteMaterialId === 'porcelain');
    assert.equal(bothCryst[0].material.color.getHex(), 0x7c3aed);
  } finally {
    if (origDoc !== undefined) globalThis.document = origDoc;
    if (origOffscreen === undefined) delete globalThis.OffscreenCanvas;
    else globalThis.OffscreenCanvas = origOffscreen;
    if (origFileReaderGlb === undefined) delete globalThis.FileReader;
    else globalThis.FileReader = origFileReaderGlb;
  }

  wglEngine.dispose();
  assert.equal(rendererMock.disposed, true);

  // Ligand geometry across all 5 styles + isCrystalRef + translucent polarity/uniform LigandSurface material
  const ligPdb2hyy = fs.readFileSync(path.join(fixturesDir, '2HYY.pdb'), 'utf8');
  const ligParsed2hyy = parsePDB(ligPdb2hyy, 'STI');
  for (const style of ['sticks', 'full-sticks', 'ball-and-stick', 'spacefill', 'surface', 'wire']) {
    const geoMap = buildLigandGeometryByElement(ligParsed2hyy.ligandAtoms, { style });
    assert.ok(geoMap.size > 0, `buildLigandGeometryByElement(${style}) should generate element meshes`);
    for (const geo of geoMap.values()) {
      setCommonAttributes(geo);
      const bvh = new MeshBVH(geo, { strategy: SAH });
      assert.ok(bvh, `${style} BVH should construct cleanly`);
      geo.boundsTree = null;
      geo.dispose();
    }
    const refMap = buildLigandGeometryByElement(ligParsed2hyy.ligandAtoms, { style, isCrystalRef: true });
    assert.ok(refMap.size > 0, `crystalRef(${style}) should generate slim stick meshes`);
    for (const geo of refMap.values()) {
      setCommonAttributes(geo);
      geo.dispose();
    }
  }
  const surfMatPol = createLigandSurfaceMaterial(
    { ligandStyle: 'surface', ligandSurfaceColorMode: 'polarity', ligandSurfaceOpacity: 0.30 },
    '#10b981',
    { renderBackend: 'webgpu' }
  );
  assert.equal(surfMatPol.transmission, 0);
  assert.equal(surfMatPol.transparent, true);
  assert.equal(surfMatPol.opacity, 0.30);
  assert.equal(surfMatPol.depthWrite, false);
  assert.ok(surfMatPol.map?.isDataTexture, 'polarity LigandSurface must attach 256x1 ramp DataTexture');
  surfMatPol.dispose();

  const surfMatUni = createLigandSurfaceMaterial(
    {
      ligandStyle: 'surface',
      ligandSurfaceColorMode: 'uniform',
      ligandSurfaceOpacity: 1.0,
      components: {
        ligand: {
          material: 'matte-clay',
          colorMode: 'uniform',
          color: '#c97855',
          roughness: 0.84,
          metalness: 0,
          opacity: 1.0,
          textureScale: 2.6,
          materialProfile: { normalScale: 0.72 },
        },
      },
    },
    '#c97855',
    { renderBackend: 'webgpu' }
  );
  assert.equal(surfMatUni.transparent, false);
  assert.equal(surfMatUni.opacity, 1.0);
  assert.equal(surfMatUni.map, null);
  assert.equal(surfMatUni.color.getHex(), 0xc97855);
  assert.ok(surfMatUni.normalMap?.isTexture, 'textured LigandSurface must receive procedural normalMap');
  assert.ok(surfMatUni.roughnessMap?.isTexture, 'textured LigandSurface must receive procedural roughnessMap');
  surfMatUni.dispose();

  const surfMatSss = createLigandSurfaceMaterial(
    {
      ligandStyle: 'surface',
      ligandSurfaceColorMode: 'uniform',
      ligandSurfaceOpacity: 1.0,
      components: {
        ligand: {
          material: 'organic-sss',
          colorMode: 'uniform',
          color: '#ebd8be',
          roughness: 0.34,
          opacity: 1.0,
          sssProfile: { transmission: 0.64, ior: 1.44, attenuationColor: '#c27d3b' },
        },
      },
    },
    '#ebd8be',
    { renderBackend: 'webgpu' }
  );
  assert.equal(surfMatSss.transparent, false);
  assert.equal(surfMatSss.transmission, 0.64);
  assert.equal(surfMatSss.ior, 1.44);
  surfMatSss.dispose();

  // Surface-only ligand mode in StudioEngine emits ONLY LigandSurface (zero inner stick meshes)
  const ligOnlyEng = new StudioEngine();
  ligOnlyEng.renderBackend = 'webgpu';
  const mockLigSurfGeo = buildMolecularSurfaceGeometry(ligParsed2hyy.ligandAtoms, {
    mode: 'vdw',
    resolution: 0.45,
    smoothPasses: 0,
    useSasaUv: false,
    aoStrength: 0.62,
  });
  const mockLigBundle = {
    ligandByElem: buildLigandGeometryByElement(ligParsed2hyy.ligandAtoms, { style: 'surface' }),
    activeLigandByElem: null,
    activeLigandSurfaceGeo: mockLigSurfGeo,
    crystalRefByElem: null,
    hasCrystalReference: false,
    showCrystalReference: false,
    hbondGeometry: null,
  };
  const ligOnlyGroup = ligOnlyEng._buildLigandGroup(
    mockLigBundle,
    createDefaultSceneAppearance().components
      ? {
          ...createDefaultSceneAppearance(),
          ligandStyle: 'surface',
          ligandSurfaceColorMode: 'uniform',
          ligandSurfaceOpacity: 1.0,
          components: {
            ...createDefaultSceneAppearance().components,
            ligand: {
              ...createDefaultSceneAppearance().components.ligand,
              material: 'polished-metal',
              colorMode: 'uniform',
              color: '#f2c14e',
              roughness: 0.10,
              metalness: 0.98,
            },
          },
        }
      : createDefaultSceneAppearance()
  );
  const ligChildNames = ligOnlyGroup.children.map((c) => c.name);
  assert.deepEqual(ligChildNames, ['LigandSurface'], 'Surface ligand must emit ONLY LigandSurface without inner sticks');
  assert.equal(ligOnlyGroup.children[0].material.metalness, 0.98);
  assert.equal(ligOnlyGroup.children[0].material.vertexColors, true);
  assert.equal(ligOnlyGroup.children[0].visibleToShadowRays, true);
  ligOnlyGroup.children[0].material.dispose();
  mockLigSurfGeo.dispose();
  for (const g of mockLigBundle.ligandByElem.values()) g.dispose();
  ligOnlyEng.dispose();

  // ViewOptics CSG slicing (plane / slab / sphere), triangle clipBufferGeometryToSlab, and Blender payload depth_fog + projection
  const unitAtoms = [{ x: 0, y: 0, z: 0, elem: 'C' }];
  const uncutSurf = buildMolecularSurfaceGeometry(unitAtoms, { mode: 'vdw', resolution: 0.35, smoothPasses: 0 });
  const planeSlicedSurf = buildMolecularSurfaceGeometry(unitAtoms, {
    mode: 'vdw',
    resolution: 0.35,
    smoothPasses: 0,
    slice: { mode: 'plane', normal: [0, 0, 1], center: [0, 0, 0], offset: 0, thickness: 14, invert: false },
  });
  const pSlicePos = planeSlicedSurf.attributes.position;
  assert.ok(pSlicePos.count > 0 && pSlicePos.count <= uncutSurf.attributes.position.count);
  let maxSliceZ = -Infinity;
  for (let i = 0; i < pSlicePos.count; i++) {
    const z = pSlicePos.getZ(i);
    if (z > maxSliceZ) maxSliceZ = z;
  }
  assert.ok(maxSliceZ < 0.65, `plane slice at z=0 should carve positive half-space (maxZ=${maxSliceZ.toFixed(2)})`);
  uncutSurf.dispose();
  planeSlicedSurf.dispose();

  const slabSlicedSurf = buildMolecularSurfaceGeometry(unitAtoms, {
    mode: 'vdw',
    resolution: 0.35,
    smoothPasses: 0,
    slice: { mode: 'slab', normal: [0, 0, 1], center: [0, 0, 0], offset: 0, thickness: 2.0, invert: false },
  });
  assert.ok(slabSlicedSurf.attributes.position.count > 0);
  slabSlicedSurf.dispose();

  const boxGeo = new THREE_WEBGPU.BoxGeometry(10, 10, 10);
  const clipSpec = buildStudioClipPlanes(
    { slabEnabled: true, slabNearOffset: -3, slabFarOffset: 3, sliceMode: 'plane-x', sliceOffset: 1, sliceAffectAtoms: true },
    { position: [0, 0, 20], target: [0, 0, 0] },
    { includeSlab: true, includeSlice: true, sliceCenter: [0, 0, 0] }
  );
  assert.equal(clipSpec.planes.length, 3);
  const clippedBox = clipBufferGeometryToSlab(boxGeo, clipSpec);
  const cbPos = clippedBox.attributes.position;
  assert.ok(cbPos.count > 0);
  for (let i = 0; i < cbPos.count; i++) {
    assert.ok(cbPos.getX(i) <= 1.01, 'plane-x at offset 1 removes x > 1');
    assert.ok(cbPos.getZ(i) >= -3.01 && cbPos.getZ(i) <= 3.01, 'slab removes z outside [-3, +3]');
  }
  boxGeo.dispose();
  clippedBox.dispose();

  const voCanvas = createMockCanvas();
  const voMock = createMockWebGLRendererFactory();
  const voEngine = new StudioEngine();
  await voEngine.init({ canvas: voCanvas, preferWebGL: true, webglRendererFactory: voMock.factory });
  await voEngine.setComplexFromPdb('2HYY', ligPdb2hyy);
  await voEngine.setViewOptics({
    projection: 'orthographic',
    orthoScale: 34,
    slabEnabled: true,
    slabNearOffset: -8,
    slabFarOffset: 10,
    fogEnabled: true,
    fogFrontIntensity: 0.35,
    fogBackIntensity: 0.75,
    fogClearHalfWidth: 6,
    focusOffset: 1.5,
  });
  const blPayload = voEngine.getBlenderScenePayload();
  assert.equal(blPayload.camera.projection, 'orthographic');
  assert.equal(blPayload.camera.ortho_scale, 34);
  assert.ok(blPayload.camera.clip_start > 0 && blPayload.camera.clip_end > blPayload.camera.clip_start);
  assert.equal(blPayload.depth_fog.enabled, true);
  assert.equal(blPayload.depth_fog.front_intensity, 0.35);
  assert.equal(blPayload.depth_fog.back_intensity, 0.75);
  assert.equal(blPayload.depth_fog.clear_half_width, 6);

  // Per-residue gap splitting, cartoon/stick overrides & StudioEngine override meshes
  const gapCa = [
    { pos: new THREE_WEBGPU.Vector3(0, 0, 0), resSeq: 45, chain: 'A', ss: 'coil', oPos: null },
    { pos: new THREE_WEBGPU.Vector3(3.8, 0, 0), resSeq: 46, chain: 'A', ss: 'coil', oPos: null },
    { pos: new THREE_WEBGPU.Vector3(7.6, 0, 0), resSeq: 47, chain: 'A', ss: 'coil', oPos: null },
    // Missing residues 48..52 (seq gap + >4.8 A spatial gap) must split ribbon cleanly without bridging
    { pos: new THREE_WEBGPU.Vector3(24.0, 0, 0), resSeq: 53, chain: 'A', ss: 'coil', oPos: null },
    { pos: new THREE_WEBGPU.Vector3(27.8, 0, 0), resSeq: 54, chain: 'A', ss: 'coil', oPos: null },
    { pos: new THREE_WEBGPU.Vector3(31.6, 0, 0), resSeq: 55, chain: 'A', ss: 'coil', oPos: null },
  ];
  const gapGeo = buildRibbonGeometry(gapCa);
  assert.ok(gapGeo && gapGeo.attributes.position.count > 0);
  const gapPos = gapGeo.attributes.position;
  let midGapXCount = 0;
  for (let i = 0; i < gapPos.count; i++) {
    const x = gapPos.getX(i);
    if (x > 9.5 && x < 22.0) midGapXCount += 1;
  }
  assert.equal(midGapXCount, 0, 'Ribbon geometry must split across missing residue gap without bridging vertices');
  gapGeo.dispose();

  // Cartoon resolution & smoothness controls monotonically refine ribbon mesh and smooth backbone curves
  const bendCa = [
    { pos: new THREE_WEBGPU.Vector3(0, 0, 0), resSeq: 1, chain: 'A', ss: 'C', oPos: null },
    { pos: new THREE_WEBGPU.Vector3(2.8, 1.9, 0.2), resSeq: 2, chain: 'A', ss: 'C', oPos: null },
    { pos: new THREE_WEBGPU.Vector3(5.6, -1.7, 0.1), resSeq: 3, chain: 'A', ss: 'E', oPos: new THREE_WEBGPU.Vector3(5.6, -1.7, 1.4) },
    { pos: new THREE_WEBGPU.Vector3(8.4, 1.8, -0.2), resSeq: 4, chain: 'A', ss: 'E', oPos: new THREE_WEBGPU.Vector3(8.4, 1.8, -1.4) },
    { pos: new THREE_WEBGPU.Vector3(11.2, 0, 0), resSeq: 5, chain: 'A', ss: 'C', oPos: null },
  ];
  const fastRib = buildRibbonGeometry(bendCa, { quality: 'fast', smoothness: 0 });
  const highRib = buildRibbonGeometry(bendCa, { quality: 'high', smoothness: 5 });
  const pubRib = buildRibbonGeometry(bendCa, { quality: 'pub', smoothness: 10 });
  const crispPubRib = buildRibbonGeometry(bendCa, { quality: 'pub', smoothness: 0 });
  assert.ok(fastRib.attributes.position.count < highRib.attributes.position.count, 'high cartoon quality must have more vertices than fast');
  assert.ok(highRib.attributes.position.count < pubRib.attributes.position.count, 'pub cartoon quality must have more vertices than high');
  let maxSmoothDelta = 0;
  for (let i = 0; i < pubRib.attributes.position.count; i++) {
    const d = Math.abs(pubRib.attributes.position.getY(i) - crispPubRib.attributes.position.getY(i));
    if (d > maxSmoothDelta) maxSmoothDelta = d;
  }
  assert.ok(maxSmoothDelta > 0.1, `Expected smoothness 0 vs 10 to reshape ribbon backbone (maxDelta=${maxSmoothDelta})`);
  fastRib.dispose();
  highRib.dispose();
  pubRib.dispose();
  crispPubRib.dispose();

  const ribbonOv = buildChainRibbonsWithOverrides('A', gapCa, {
    hidden: ['A:47'],
    colors: { 'A:46': '#e11d48' },
  });
  assert.ok(ribbonOv.baseGeo);
  assert.ok(ribbonOv.overrideGeos instanceof Map && ribbonOv.overrideGeos.has('#e11d48'));
  ribbonOv.baseGeo.dispose();
  for (const g of ribbonOv.overrideGeos.values()) g.dispose();

  const sampleStickAtoms = [
    { x: 0, y: 0, z: 0, elem: 'C', chain: 'A', resSeq: 25 },
    { x: 1.5, y: 0, z: 0, elem: 'O', chain: 'A', resSeq: 25 },
    { x: 4.0, y: 0, z: 0, elem: 'C', chain: 'B', resSeq: 25 },
  ];
  const basBuckets = buildBallAndStickByElement(sampleStickAtoms, {
    colorOverrideMap: { 'A:25': '#0b63ce' },
  });
  assert.ok(basBuckets.has('C_OVR_0b63ce'));
  assert.ok(basBuckets.has('C'));
  assert.ok(basBuckets.has('O'));
  for (const g of basBuckets.values()) g.dispose();

  await voEngine.setSceneAppearance({
    ...baseAppearance,
    residueOverrides: {
      hidden: ['A:285', 'A:286'],
      sticks: ['A:315'],
      hiddenSticks: [],
      colors: { 'A:381': '#e11d48', 'A:315': '#0b63ce' },
    },
  });
  const meshNames = [];
  voEngine.activeSceneGroup.traverse((obj) => {
    if (obj.isMesh && obj.name) meshNames.push(obj.name);
  });
  assert.ok(
    meshNames.some((n) => n.startsWith('ProteinCartoonOverride_')),
    `Expected ProteinCartoonOverride_* mesh, saw: ${meshNames.join(', ')}`
  );
  assert.ok(
    meshNames.some((n) => n.startsWith('PocketOverride_')),
    `Expected PocketOverride_* mesh, saw: ${meshNames.join(', ')}`
  );
  voEngine.dispose();

  // 12. Initial camera-aligned view-plane CSG slice, applyCameraSnapshot view-slice rebuild,
  //     and WebGL2-only fog overlay context contract (never 2d)
  const fogRequestedContexts = [];
  const createdFogChildren = [];
  const fogCanvasSpy = {
    width: 0,
    height: 0,
    clientWidth: 640,
    clientHeight: 480,
    style: {},
    parentElement: null,
    addEventListener() {},
    removeEventListener() {},
    getContext(kind) {
      fogRequestedContexts.push(kind);
      return null;
    },
  };
  const prevDoc = globalThis.document;
  globalThis.document = {
    createElement(tag) {
      assert.equal(tag, 'canvas');
      return fogCanvasSpy;
    },
  };
  try {
    const sliceCanvas = createMockCanvas();
    sliceCanvas.parentElement = {
      children: createdFogChildren,
      insertBefore(el) {
        el.parentElement = this;
        createdFogChildren.push(el);
      },
      appendChild(el) {
        el.parentElement = this;
        createdFogChildren.push(el);
      },
      removeChild(el) {
        el.parentElement = null;
      },
    };
    const sliceMock = createMockWebGLRendererFactory();
    const sliceEngine = new StudioEngine();
    await sliceEngine.init({
      canvas: sliceCanvas,
      preferWebGL: true,
      webglRendererFactory: sliceMock.factory,
    });
    assert.equal(
      fogRequestedContexts.includes('2d'),
      false,
      'init() must not lock _fogOverlayCanvas to a 2d context'
    );

    const sliceAppearance = {
      ...baseAppearance,
      surfaceMode: 'vdw',
      surfaceQuality: 'fast',
      surfaceSmoothness: 0,
      viewOptics: {
        ...baseAppearance.viewOptics,
        sliceMode: 'view-plane',
        sliceOffset: 0.0,
        fogEnabled: true,
        fogFrontIntensity: 0.35,
        fogBackIntensity: 0.72,
      },
      components: {
        ...baseAppearance.components,
        cartoon: { ...baseAppearance.components.cartoon, visible: false },
        surface: { ...baseAppearance.components.surface, visible: true, opacity: 1.0, material: 'satin-studio' },
      },
    };

    await sliceEngine.setComplexFromPdb('2HYY', ligPdb2hyy, {
      sceneAppearance: sliceAppearance,
      cameraSnapshot: { position: [40, 0, 0], target: [0, 0, 0], up: [0, 1, 0], fovDeg: 36 },
    });
    assert.ok(fogRequestedContexts.includes('webgl2'), 'fog pass must request webgl2 context');
    assert.equal(fogRequestedContexts.includes('2d'), false);
    assert.equal(sliceEngine._fogGlUnavailable, true);
    assert.equal(fogCanvasSpy.style.opacity, '0');

    let sliceSurfX = null;
    sliceEngine.activeSceneGroup.traverse((o) => {
      if (o.isMesh && o.name === 'ProteinSurface') sliceSurfX = o;
    });
    assert.ok(sliceSurfX, 'Expected initial ProteinSurface for +X view-plane slice');
    const posX = sliceSurfX.geometry.attributes.position;
    let maxInitialX = -Infinity;
    let maxInitialZ = -Infinity;
    for (let i = 0; i < posX.count; i++) {
      if (posX.getX(i) > maxInitialX) maxInitialX = posX.getX(i);
      if (posX.getZ(i) > maxInitialZ) maxInitialZ = posX.getZ(i);
    }
    assert.ok(maxInitialX < 0.75, `Initial cameraSnapshot along +X must carve x > 0 (maxX=${maxInitialX.toFixed(2)})`);
    assert.ok(maxInitialZ > 1.5, `Initial +X view-plane must preserve +Z vertices (maxZ=${maxInitialZ.toFixed(2)})`);

    await sliceEngine.applyCameraSnapshot({
      position: [0, 0, 40],
      target: [0, 0, 0],
      up: [0, 1, 0],
      fovDeg: 36,
    });
    assert.ok(
      Math.abs(sliceEngine._lastViewForward[2] + 1) < 1e-4,
      'applyCameraSnapshot must update _lastViewForward to [0,0,-1]'
    );
    let sliceSurfZ = null;
    sliceEngine.activeSceneGroup.traverse((o) => {
      if (o.isMesh && o.name === 'ProteinSurface') sliceSurfZ = o;
    });
    assert.ok(sliceSurfZ, 'Expected rebuilt ProteinSurface after applyCameraSnapshot');
    const posZ = sliceSurfZ.geometry.attributes.position;
    let maxAfterX = -Infinity;
    let maxAfterZ = -Infinity;
    for (let i = 0; i < posZ.count; i++) {
      if (posZ.getX(i) > maxAfterX) maxAfterX = posZ.getX(i);
      if (posZ.getZ(i) > maxAfterZ) maxAfterZ = posZ.getZ(i);
    }
    assert.ok(maxAfterZ < 0.75, `Updated +Z camera must re-slice +Z (maxZ=${maxAfterZ.toFixed(2)})`);
    assert.ok(maxAfterX > 1.5, `Updated +Z camera must restore +X (maxX=${maxAfterX.toFixed(2)})`);

    sliceEngine.dispose();
  } finally {
    globalThis.document = prevDoc;
  }

  // 13. Manual 3-Point Light Rig physics (flux-compensated size, disabled light zeroing)
  //     and fast lighting-only update path in StudioEngine (no geometry/scene rebuild)
  {
    const baselineEnv = resolveStudioEnvironment({
      ...baseAppearance,
      lighting: 'sculpted-studio',
      shadowStrength: 0.5,
      lightRig: { enabled: false },
    });
    const customRig = applyLightRigTemplate('rembrandt', 'sculpted-studio');
    customRig.lights[0] = {
      ...customRig.lights[0],
      azimuthDeg: -45,
      elevationDeg: 55,
      distance: 1.25,
      intensity: 1.0,
      size: 2.0,
      color: '#ff9944',
      enabled: true,
    };
    customRig.lights[1] = {
      ...customRig.lights[1],
      enabled: false,
    };
    const manualEnv = resolveStudioEnvironment({
      ...baseAppearance,
      lighting: 'sculpted-studio',
      shadowStrength: 0.5,
      lightRig: customRig,
    });
    assert.equal(manualEnv.lights.length, 3);
    const expKeyPos = sphericalToStudioPos(customRig.lights[0]);
    for (let k = 0; k < 3; k += 1) {
      assert.ok(
        Math.abs(manualEnv.lights[0].studioPos[k] - expKeyPos[k]) < 1e-3,
        `Key studioPos[${k}] should match sphericalToStudioPos`
      );
    }
    assert.equal(manualEnv.lights[0].color, 0xff9944);
    assert.ok(Math.abs(manualEnv.lights[0].w - baselineEnv.lights[0].w * 2.0) < 0.05);
    // Flux compensation: 2x width & height (4x area) => 1/4 radiance, same total flux
    const baseFlux = baselineEnv.lights[0].intensity * baselineEnv.lights[0].w * baselineEnv.lights[0].h;
    const manFlux = manualEnv.lights[0].intensity * manualEnv.lights[0].w * manualEnv.lights[0].h;
    assert.ok(
      Math.abs(manFlux - baseFlux) / baseFlux < 0.02,
      `Expected area-light flux conservation (base=${baseFlux.toFixed(2)}, man=${manFlux.toFixed(2)})`
    );
    assert.equal(manualEnv.lights[1].enabled, false);
    assert.equal(manualEnv.lights[1].intensity, 0);
    assert.equal(manualEnv.lights[1].webglIntensity, 0);

    // Fast lighting-only update inside StudioEngine (must NOT rebuild activeSceneGroup)
    const fastCanvas = createMockCanvas();
    const fastMock = createMockWebGLRendererFactory();
    const fastEngine = new StudioEngine();
    await fastEngine.init({
      canvas: fastCanvas,
      preferWebGL: true,
      webglRendererFactory: fastMock.factory,
    });
    const initApp = {
      ...baseAppearance,
      lighting: 'sculpted-studio',
      shadowStrength: 0.5,
      components: {
        ...baseAppearance.components,
        surface: { ...baseAppearance.components.surface, visible: false },
        cartoon: { ...baseAppearance.components.cartoon, visible: true },
      },
    };
    await fastEngine.setComplexFromPdb('2HYY', ligPdb2hyy, { sceneAppearance: initApp });
    const origGroup = fastEngine.activeSceneGroup;
    const origDirLights = fastEngine.activeLights.filter((l) => l.isDirectionalLight);
    assert.equal(origDirLights.length, 3);
    const origKeyPos = origDirLights[0].position.clone();

    await fastEngine.setSceneAppearance({
      ...initApp,
      lightRig: customRig,
    });
    assert.equal(
      fastEngine.activeSceneGroup,
      origGroup,
      'Manual lightRig drag/update must NOT rebuild activeSceneGroup'
    );
    const updatedDirLights = fastEngine.activeLights.filter((l) => l.isDirectionalLight);
    assert.equal(
      updatedDirLights[0],
      origDirLights[0],
      'Pure lightRig position/color update should update DirectionalLight in-place without recreating lights'
    );
    assert.ok(
      updatedDirLights[0].position.distanceTo(origKeyPos) > 10,
      'Key light world position must move immediately on manual lightRig update'
    );
    assert.equal(updatedDirLights[0].color.getHex(), 0xff9944);
    assert.equal(updatedDirLights[1].intensity, 0, 'Disabled Rim light must have 0 intensity in WebGL2');
    assert.equal(updatedDirLights[1].visible, false, 'Disabled Rim light must be hidden in WebGL2');

    // Blender scene payload exports custom manual lights automatically
    const blenderPayload = fastEngine.getBlenderScenePayload();
    assert.equal(blenderPayload.lights.length, 3);
    assert.equal(blenderPayload.lights[0].color_hex, '#ff9944');
    assert.equal(blenderPayload.lights[1].intensity, 0);

    fastEngine.dispose();
  }

  console.log('PASS @kite-studio/studio-pathtracer WYSIWYG scene, 12 materials, procedural textures, WebGL2 fallback & labels suite');
} finally {
  hooks.deregister();
}
