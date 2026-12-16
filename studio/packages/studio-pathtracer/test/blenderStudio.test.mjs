import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { registerHooks } from 'node:module';
import { fileURLToPath } from 'node:url';
import { createDefaultSceneAppearance } from '@kite-studio/scene';
import { createKiteBridge } from '../../bridge/src/bridge.js';

// oidn-webgpu uses extensionless relative imports handled by Vite; stub it in raw Node tests.
const oidnStubHooks = registerHooks({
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
  BLENDER_COMPONENTS,
  BLENDER_LIGHT_RIGS,
  BLENDER_MATERIALS,
  BLENDER_SCENE_PRESETS,
  StudioEngine,
  blurToFstop,
  compositeLinearRgba,
  computeBasisFromSnapshot,
  computeDofFocusDistance,
  computeStudioLightsFromRecipe,
  createLookRecipeFromPreset,
  encodeUncompressedTiff,
  getBlenderMaterialDef,
  injectPngPhysDpi,
  levelUpVector,
  mapRecipeToViewportMaterialProps,
  mmToPixels,
  readPngPhysDpi,
} = await import('../src/index.js');
oidnStubHooks.deregister();

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../../..');

function buildMinimal1x1Png() {
  // Valid 1x1 RGBA transparent PNG (signature + IHDR + IDAT + IEND)
  return Uint8Array.from([
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
    0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
    0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89,
    0x00, 0x00, 0x00, 0x0b, 0x49, 0x44, 0x41, 0x54,
    0x78, 0x9c, 0x63, 0x60, 0x00, 0x02, 0x00, 0x00,
    0x05, 0x00, 0x01, 0x7a, 0x5e, 0xab, 0x3f,
    0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
    0xae, 0x42, 0x60, 0x82,
  ]);
}

test('Golden 1: Trackball camera basis preserves 90°/179° roll and levelUpVector aligns horizon cleanly', () => {
  const roll90 = computeBasisFromSnapshot({
    position: [0, 0, 42],
    target: [0, 0, 0],
    up: [1, 0, 0],
  });
  assert.ok(Math.abs(roll90.up.x - 1) < 1e-6);
  assert.ok(Math.abs(roll90.up.y) < 1e-6);
  assert.ok(Math.abs(roll90.forward.z - 1) < 1e-6);
  assert.ok(Math.abs(roll90.right.dot(roll90.up)) < 1e-6);

  const roll179 = computeBasisFromSnapshot({
    position: [10, 5, 35],
    target: [0, 0, 0],
    up: [0.02, -0.9998, 0],
  });
  assert.ok(roll179.up.y < -0.8, '179 deg inverted Mol* roll must not flip on sync');

  const leveled = levelUpVector([0, 0, 42], [0, 0, 0], [1, 0, 0]);
  assert.ok(Math.abs(leveled[0]) < 1e-6);
  assert.ok(Math.abs(leveled[1] - 1) < 1e-6);

  const topViewLeveled = levelUpVector([0, 40, 0], [0, 0, 0], [1, 0, 0]);
  const topLen = Math.hypot(...topViewLeveled);
  assert.ok(Math.abs(topLen - 1) < 1e-6);
  assert.ok(Math.abs(topViewLeveled[1]) < 1e-5, 'top-down level vector stays orthogonal to +Y view');

  // Persistent 3D world DOF focus distance stays locked across lateral pan
  const dOrbit = computeDofFocusDistance([5, 0, 40], [5, 0, 0], null);
  assert.equal(dOrbit, 40);
  const dPinned = computeDofFocusDistance([8, 2, 40], [8, 2, 0], [0, 0, 12]);
  assert.ok(Math.abs(dPinned - 28) < 1e-6, `expected pinned focus projection 28 Å, got ${dPinned}`);
});

test('Golden 2: Linear-light alpha-over removes sRGB halo, yields exact #FFFFFF, and writes 600 DPI PNG & TIFF', () => {
  const fg = new Uint8ClampedArray([
    0, 0, 0, 0,        // fully transparent pixel
    0, 0, 0, 128,      // 50% coverage dark edge
    255, 120, 40, 255, // opaque foreground
    255, 255, 255, 0,  // fully transparent corner
  ]);
  const compWhite = compositeLinearRgba(fg, 2, 2, { mode: 'white' });
  // Pure white corner & background pixels == exact (255, 255, 255, 255)
  assert.deepEqual(Array.from(compWhite.subarray(0, 4)), [255, 255, 255, 255]);
  assert.deepEqual(Array.from(compWhite.subarray(12, 16)), [255, 255, 255, 255]);
  // Anti-aliased 50% black edge in linear light (~0.498 linear -> ~187 sRGB, NOT muddy 128 sRGB)
  assert.ok(
    compWhite[4] >= 184 && compWhite[4] <= 190,
    `Expected linear-light composited edge ~187, got ${compWhite[4]}`
  );
  assert.equal(compWhite[7], 255);
  // Opaque pixel untouched
  assert.deepEqual(Array.from(compWhite.subarray(8, 12)), [255, 120, 40, 255]);

  // Transparent background preserves RGBA untouched
  const compAlpha = compositeLinearRgba(fg, 2, 2, { mode: 'transparent' });
  assert.deepEqual(Array.from(compAlpha), Array.from(fg));

  // Radial studio vignette preserves exact center hex at image center and edge hex at corners
  const radialIn = new Uint8ClampedArray(3 * 3 * 4);
  const compRadial = compositeLinearRgba(radialIn, 3, 3, {
    mode: 'radial',
    centerHex: '#F6F4F0',
    edgeHex: '#102030',
    radialRadius: 1.0,
  });
  const centerIdx = (1 * 3 + 1) * 4;
  assert.deepEqual(Array.from(compRadial.subarray(centerIdx, centerIdx + 4)), [246, 244, 240, 255]);
  assert.deepEqual(Array.from(compRadial.subarray(0, 4)), [16, 32, 48, 255]);

  // PNG pHYs 600 DPI injection
  const pngWithDpi = injectPngPhysDpi(buildMinimal1x1Png(), 600);
  assert.equal(readPngPhysDpi(pngWithDpi), 600);

  // Baseline uncompressed LE TIFF encoder with 600 DPI tags
  const tiff = encodeUncompressedTiff(compWhite, 2, 2, { dpi: 600, includeAlpha: false });
  assert.equal(String.fromCharCode(tiff[0], tiff[1]), 'II');
  const dv = new DataView(tiff.buffer, tiff.byteOffset, tiff.byteLength);
  assert.equal(dv.getUint16(2, true), 42);
  const ifdCount = dv.getUint16(8, true);
  assert.equal(ifdCount, 12);
  // Verify XResolution / YResolution tag values (tag 282)
  let foundXRes = null;
  for (let i = 0; i < ifdCount; i += 1) {
    const pos = 10 + i * 12;
    if (dv.getUint16(pos, true) === 282) {
      const valOff = dv.getUint32(pos + 8, true);
      foundXRes = dv.getUint32(valOff, true);
    }
  }
  assert.equal(foundXRes, 600);
});

test('Golden 3: Blender LookRecipe catalog, 9 shaders, journal mm@DPI math, blurToFstop, and Å light scaling', () => {
  assert.equal(BLENDER_COMPONENTS.length, 7);
  assert.ok(BLENDER_COMPONENTS.some((c) => c.id === 'crystalLigand'));
  assert.equal(BLENDER_MATERIALS.length, 9);
  assert.equal(BLENDER_SCENE_PRESETS.length, 4);
  assert.equal(BLENDER_LIGHT_RIGS.length, 4);

  const jc = createLookRecipeFromPreset('journal_clean');
  assert.equal(jc.preset_id, 'journal_clean');
  assert.equal(jc.world.bg_mode, 'white');
  assert.equal(jc.components.cartoon.material_id, 'porcelain');
  assert.equal(jc.components.ligand.material_id, 'glossy_enamel');

  const glassDef = getBlenderMaterialDef('glass_reveal');
  assert.ok(glassDef.defaults.ior <= 1.05, 'glass_reveal must keep low IOR by default');
  assert.equal(glassDef.defaults.shell_shadow, false);

  assert.equal(mmToPixels(89, 600), 2102);
  assert.equal(mmToPixels(183, 600), 4323);
  assert.equal(mmToPixels(180, 300), 2126);

  const fLowBlur = blurToFstop(10, 24);
  const fHighBlur = blurToFstop(90, 24);
  assert.ok(fLowBlur > fHighBlur, 'higher blur must decrease f-stop monotonically');
  assert.ok(blurToFstop(50, 60) > blurToFstop(50, 20), 'f-stop adapts to scene radius');

  const lightsSmall = computeStudioLightsFromRecipe(jc.lighting, null, 20);
  const lightsLarge = computeStudioLightsFromRecipe(jc.lighting, null, 80);
  assert.ok(lightsLarge[0].width > lightsSmall[0].width * 3.5);

  const vpGhost = mapRecipeToViewportMaterialProps({
    material_id: 'ghost_shell',
    ...getBlenderMaterialDef('ghost_shell').defaults,
  });
  assert.equal(vpGhost.transparent, true);
  assert.ok(vpGhost.opacity < 0.5);
});

test('Golden 4: StudioEngine.exportGlbBlob({ includeAllComponents: true }) includes ProteinSurface even when surface starts hidden', async () => {
  const mockCanvas = {
    width: 320,
    height: 240,
    clientWidth: 320,
    clientHeight: 240,
    style: {},
    ownerDocument: { addEventListener() {}, removeEventListener() {} },
    addEventListener() {},
    removeEventListener() {},
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 320, height: 240 };
    },
    toDataURL() {
      return 'data:image/png;base64,iVBORw0KGgo=';
    },
  };
  const rendererFactory = () => ({
    shadowMap: { enabled: false, type: 0 },
    getContext: () => ({
      RENDERER: 0x1f01,
      VENDOR: 0x1f00,
      MAX_TEXTURE_SIZE: 0x0d33,
      getExtension: () => null,
      getParameter: (p) => (p === 0x0d33 ? 8192 : 'Mock'),
    }),
    setPixelRatio() {},
    setSize() {},
    render() {},
    dispose() {},
  });

  const engine = new StudioEngine();
  await engine.init({ canvas: mockCanvas, webglRendererFactory: rendererFactory });

  const origDoc = globalThis.document;
  const origOffscreen = globalThis.OffscreenCanvas;
  const origFileReader = globalThis.FileReader;
  class MockCanvas2D {
    constructor(w = 1, h = 1) {
      this.width = w;
      this.height = h;
    }
    getContext() {
      return {
        fillStyle: '#000',
        fillRect() {},
        translate() {},
        scale() {},
        createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
        getImageData: (_x, _y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
        putImageData() {},
        drawImage() {},
      };
    }
    async convertToBlob({ type = 'image/png' } = {}) {
      return new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])], { type });
    }
  }
  try {
    delete globalThis.document;
    globalThis.OffscreenCanvas = MockCanvas2D;
    globalThis.FileReader = class {
      readAsArrayBuffer(blob) {
        blob.arrayBuffer().then((buf) => {
          this.result = buf;
          this.onloadend?.();
        });
      }
    };

    const pdb2hyy = fs.readFileSync(path.join(repoRoot, 'fixtures', '2HYY.pdb'), 'utf8');
    const app = createDefaultSceneAppearance();
    assert.equal(app.components.surface.visible, false, 'default appearance hides surface');
    await engine.setComplexFromPdb('2HYY', pdb2hyy, { sceneAppearance: app });

    let liveSurfaceBefore = false;
    engine.activeSceneGroup.traverse((o) => {
      if (o?.isMesh && o.userData?.kiteComponent === 'surface') liveSurfaceBefore = true;
    });
    assert.equal(liveSurfaceBefore, false);

    const glbBlob = await engine.exportGlbBlob({ includeAllComponents: true });
    const bytes = new Uint8Array(await glbBlob.arrayBuffer());
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const jsonLen = dv.getUint32(12, true);
    const gltfJson = JSON.parse(
      new TextDecoder().decode(bytes.subarray(20, 20 + jsonLen))
    );
    const meshNames = (gltfJson.nodes || []).map((n) => n.name).filter(Boolean);
    assert.ok(
      meshNames.includes('ProteinSurface'),
      `Expected ProteinSurface in GLB nodes even when surface.visible=false; got ${meshNames.join(', ')}`
    );

    let liveSurfaceAfter = false;
    engine.activeSceneGroup.traverse((o) => {
      if (o?.isMesh && o.userData?.kiteComponent === 'surface') liveSurfaceAfter = true;
    });
    assert.equal(liveSurfaceAfter, false, 'temporary surface node must be cleaned after export');
  } finally {
    engine.dispose();
    if (origDoc === undefined) delete globalThis.document;
    else globalThis.document = origDoc;
    if (origOffscreen === undefined) delete globalThis.OffscreenCanvas;
    else globalThis.OffscreenCanvas = origOffscreen;
    if (origFileReader === undefined) delete globalThis.FileReader;
    else globalThis.FileReader = origFileReader;
  }
});

test('Golden 5: Approved External URLs, First-Use Intro Dialog, Trademark Naming & Live Viewport contracts', async () => {
  const openedUrls = [];
  const prevOpen = globalThis.open;
  globalThis.open = (u, target, rel) => openedUrls.push({ u, target, rel });
  try {
    const bridge = createKiteBridge();
    assert.equal(await bridge.openExternalUrl('https://fund.blender.org/'), true);
    assert.equal(await bridge.openExternalUrl('https://www.blender.org/download/'), true);
    assert.equal(openedUrls.length, 2);
    assert.equal(openedUrls[0].u, 'https://fund.blender.org/');
    assert.equal(openedUrls[1].u, 'https://www.blender.org/download/');
    assert.equal(await bridge.openExternalUrl('https://evil.example.com/'), false);
    assert.equal(await bridge.openExternalUrl('https://fund.blender.org.evil.com/'), false);
    assert.equal(await bridge.openExternalUrl('https://user@fund.blender.org/'), false);
    assert.equal(await bridge.openExternalUrl('javascript:alert(1)'), false);
    assert.equal(await bridge.stopLiveBlenderWorker(), false);
    assert.equal(await bridge.acknowledgeBlenderIntro(1), 0);
    assert.equal(await bridge.getBlenderBridgeScript(), null);
  } finally {
    if (prevOpen === undefined) delete globalThis.open;
    else globalThis.open = prevOpen;
  }

  const winSrc = fs.readFileSync(
    path.join(repoRoot, 'apps', 'shell-tauri', 'src', 'blenderRenderWindow.js'),
    'utf8'
  );
  assert.ok(winSrc.includes('mbs-btn-support-blender'));
  assert.ok(winSrc.includes('https://fund.blender.org/'));
  assert.ok(winSrc.includes('mbs-density-min') && winSrc.includes('mbs-density-max'));
  assert.ok(winSrc.includes('renderLiveBlenderFrame'));
  assert.ok(winSrc.includes('mbs-live-backdrop') && winSrc.includes('mbs-live-img'));
  assert.ok(winSrc.includes('mbs-intro-modal'));
  assert.ok(winSrc.includes('mbs-intro-ok-btn') && winSrc.includes('mbs-intro-cancel-btn'));
  assert.ok(winSrc.includes('mbs-btn-about-blender') && winSrc.includes('mbs-intro-view-script-btn'));
  assert.ok(winSrc.includes('acknowledgeBlenderIntro') && winSrc.includes('getBlenderBridgeScript'));
  assert.ok(winSrc.includes('KITE Studio — Render with Blender'));
  assert.equal(winSrc.includes('>Blender Studio<'), false, 'Window title must not use conflicting Blender Studio mark');
});

test('Golden 6: exportGlbBlob emits zero duplicate Ligand/HBond nodes when redocked Sticks hides Crystal Overlay', async () => {
  const mockCanvas = {
    width: 320,
    height: 240,
    clientWidth: 320,
    clientHeight: 240,
    style: {},
    ownerDocument: { addEventListener() {}, removeEventListener() {} },
    addEventListener() {},
    removeEventListener() {},
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 320, height: 240 };
    },
    toDataURL() {
      return 'data:image/png;base64,iVBORw0KGgo=';
    },
  };
  const rendererFactory = () => ({
    shadowMap: { enabled: false, type: 0 },
    getContext: () => ({
      RENDERER: 0x1f01,
      VENDOR: 0x1f00,
      MAX_TEXTURE_SIZE: 0x0d33,
      getExtension: () => null,
      getParameter: (p) => (p === 0x0d33 ? 8192 : 'Mock'),
    }),
    setPixelRatio() {},
    setSize() {},
    render() {},
    dispose() {},
  });

  const origDoc = globalThis.document;
  const origOffscreen = globalThis.OffscreenCanvas;
  const origFileReader = globalThis.FileReader;
  class MockCanvas2D {
    constructor(w = 1, h = 1) {
      this.width = w;
      this.height = h;
    }
    getContext() {
      return {
        fillStyle: '#000',
        fillRect() {},
        translate() {},
        scale() {},
        createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
        getImageData: (_x, _y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
        putImageData() {},
        drawImage() {},
      };
    }
    async convertToBlob({ type = 'image/png' } = {}) {
      return new Blob([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])], { type });
    }
  }

  const engine = new StudioEngine();
  try {
    delete globalThis.document;
    globalThis.OffscreenCanvas = MockCanvas2D;
    globalThis.FileReader = class {
      readAsArrayBuffer(blob) {
        blob.arrayBuffer().then((buf) => {
          this.result = buf;
          this.onloadend?.();
        });
      }
    };

    await engine.init({ canvas: mockCanvas, webglRendererFactory: rendererFactory });
    const pdb2hyy = fs.readFileSync(path.join(repoRoot, 'fixtures', '2HYY.pdb'), 'utf8');
    const app = createDefaultSceneAppearance();
    app.ligandStyle = 'sticks';
    app.components.crystalLigand.visible = false;
    await engine.setComplexFromPdb('2HYY', pdb2hyy, { sceneAppearance: app });

    const bundle = engine.cachedBundles.get('2HYY');
    const poseCoords = new Float32Array(bundle.parsed.ligandAtoms.length * 3);
    bundle.parsed.ligandAtoms.forEach((a, i) => {
      poseCoords[i * 3] = a.x + 0.35;
      poseCoords[i * 3 + 1] = a.y - 0.25;
      poseCoords[i * 3 + 2] = a.z + 0.15;
    });
    await engine.setLigandPoseStatic(poseCoords, -9.2, {
      runId: 2,
      poseId: 1,
      isRedock: true,
      showCrystalReference: false,
      crystalRmsd: 0.45,
    });

    const parseNodeNames = async (opts) => {
      const blob = await engine.exportGlbBlob(opts);
      const bytes = new Uint8Array(await blob.arrayBuffer());
      const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const jsonLen = dv.getUint32(12, true);
      const gltfJson = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLen)));
      return (gltfJson.nodes || []).map((n) => n.name).filter(Boolean);
    };

    const allNames = await parseNodeNames({ includeAllComponents: true });
    for (const expectedName of ['Ligand_C', 'Ligand_N', 'Ligand_O', 'CrystalLigand_C', 'CrystalLigand_N', 'CrystalLigand_O', 'HBonds']) {
      const count = allNames.filter((n) => n === expectedName).length;
      assert.equal(count, 1, `Expected ${expectedName} exactly once in includeAllComponents GLB; got ${count} (${allNames.join(', ')})`);
    }

    const visNames = await parseNodeNames({ includeAllComponents: false });
    assert.equal(visNames.filter((n) => n === 'Ligand_C').length, 1);
    assert.equal(visNames.filter((n) => n === 'HBonds').length, 1);
    assert.equal(visNames.some((n) => n.startsWith('CrystalLigand_')), false);
    assert.equal(visNames.includes('ProteinSurface'), false);
  } finally {
    engine.dispose();
    if (origDoc === undefined) delete globalThis.document;
    else globalThis.document = origDoc;
    if (origOffscreen === undefined) delete globalThis.OffscreenCanvas;
    else globalThis.OffscreenCanvas = origOffscreen;
    if (origFileReader === undefined) delete globalThis.FileReader;
    else globalThis.FileReader = origFileReader;
  }
});
