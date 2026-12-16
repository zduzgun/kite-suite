import * as THREE from 'three/webgpu';
import { TrackballControls } from 'three/examples/jsm/controls/TrackballControls.js';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { RectAreaLightTexturesLib } from 'three/examples/jsm/lights/RectAreaLightTexturesLib.js';

if (typeof THREE.RectAreaLightNode?.setLTC === 'function') {
  THREE.RectAreaLightNode.setLTC(RectAreaLightTexturesLib.init());
}
import {
  PhysicalCamera,
  ShapedAreaLight,
  ProceduralEquirectTexture,
} from 'three-gpu-pathtracer';
import {
  WebGPUPathTracer,
  OIDNDenoiser,
  RANDOM_SOBOL,
  TRANSMISSIVE_BACKGROUND_ENVIRONMENT,
} from 'three-gpu-pathtracer/webgpu';
import { initUNetFromURL } from 'oidn-webgpu';
import {
  buildDynamicComplexConfig,
  computeProteinStageMetrics,
  COMPLEX_CONFIGS,
  CPK_COLORS,
  PRESET_DEFINITIONS,
  parsePDB,
  fromParsedComplex,
  mapLigandPoseCoords,
  buildMolecularSurfaceGeometry,
  meshChunkToBufferGeometry,
  buildChainRibbonsWithOverrides,
  buildRibbonGeometry,
  buildBallAndStickByElement,
  buildLigandGeometryByElement,
  extractPocketAndHBonds,
  buildStudioClipPlanes,
  clipBufferGeometryToSlab,
} from './molGeometry.js';
import {
  applyStylePresetToAppearance,
  createDefaultSceneAppearance,
  createDefaultViewOptics,
  normalizeResidueKey,
  normalizeResidueOverrides,
  normalizeSceneAppearance,
  normalizeViewOptics,
  resolveSurfaceQualitySpec,
} from '@kite-studio/scene';
import {
  createComponentMaterial,
  createLigandSurfaceMaterial,
  resolveStudioEnvironment,
} from './materialTextures.js';

export { COMPLEX_CONFIGS, PRESET_DEFINITIONS };

const MAX_CACHED_SURFACES = 2;

const GLB_EXPORT_TEXTURE_SLOTS = Object.freeze([
  'map',
  'normalMap',
  'roughnessMap',
  'metalnessMap',
  'emissiveMap',
  'aoMap',
  'clearcoatMap',
  'clearcoatRoughnessMap',
  'clearcoatNormalMap',
  'sheenColorMap',
  'sheenRoughnessMap',
  'transmissionMap',
  'thicknessMap',
  'iridescenceMap',
  'iridescenceThicknessMap',
  'anisotropyMap',
]);

/**
 * Converts a `THREE.DataTexture` into a `THREE.CanvasTexture` backed by a 2D `<canvas>`
 * or `OffscreenCanvas` so Three.js `GLTFExporter.buildMetalRoughTextureAsync()` can safely
 * composite `roughnessMap`/`metalnessMap` channels via `ctx.drawImage()`.
 *
 * @param {THREE.DataTexture} dataTex
 * @returns {THREE.CanvasTexture | null}
 */
export function createCanvasTextureFromDataTexture(dataTex) {
  const img = dataTex?.image;
  const width = Number(img?.width) || 0;
  const height = Number(img?.height) || 0;
  const raw = img?.data;
  if (!dataTex?.isDataTexture || !raw || width <= 0 || height <= 0) {
    return null;
  }

  let canvas = null;
  if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
    canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
  } else if (typeof OffscreenCanvas !== 'undefined') {
    canvas = new OffscreenCanvas(width, height);
  }
  if (!canvas || typeof canvas.getContext !== 'function') {
    return null;
  }

  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;

  const expectedLen = width * height * 4;
  const clamped = new Uint8ClampedArray(expectedLen);
  if (raw.length === expectedLen) {
    clamped.set(raw);
  } else if (raw.length === width * height) {
    for (let i = 0; i < width * height; i += 1) {
      const v = raw[i];
      const off = i * 4;
      clamped[off] = v;
      clamped[off + 1] = v;
      clamped[off + 2] = v;
      clamped[off + 3] = 255;
    }
  } else {
    const n = Math.min(expectedLen, raw.length);
    for (let i = 0; i < n; i += 1) clamped[i] = raw[i];
  }

  if (typeof ImageData !== 'undefined') {
    ctx.putImageData(new ImageData(clamped, width, height), 0, 0);
  } else {
    const imgData = ctx.createImageData(width, height);
    imgData.data.set(clamped);
    ctx.putImageData(imgData, 0, 0);
  }

  const canvasTex = new THREE.CanvasTexture(canvas);
  canvasTex.name = dataTex.name || '';
  canvasTex.colorSpace = dataTex.colorSpace;
  canvasTex.wrapS = dataTex.wrapS;
  canvasTex.wrapT = dataTex.wrapT;
  canvasTex.magFilter = dataTex.magFilter;
  canvasTex.minFilter = dataTex.minFilter;
  canvasTex.flipY = Boolean(dataTex.flipY);
  canvasTex.generateMipmaps = Boolean(dataTex.generateMipmaps);
  canvasTex.channel = dataTex.channel ?? 0;
  if (dataTex.repeat) canvasTex.repeat.copy(dataTex.repeat);
  if (dataTex.offset) canvasTex.offset.copy(dataTex.offset);
  if (dataTex.center) canvasTex.center.copy(dataTex.center);
  if (Number.isFinite(dataTex.rotation)) canvasTex.rotation = dataTex.rotation;
  canvasTex.updateMatrix();
  canvasTex.needsUpdate = true;
  return canvasTex;
}

export function computeCameraBasis(cfg) {
  const forward = new THREE.Vector3(...cfg.cameraDir).normalize();
  const rawUp = new THREE.Vector3(...(cfg.cameraUp || [0, 1, 0])).normalize();
  const right = new THREE.Vector3().crossVectors(rawUp, forward).normalize();
  const up = new THREE.Vector3().crossVectors(forward, right).normalize();
  const target = new THREE.Vector3()
    .addScaledVector(up, cfg.targetUpShift || 0)
    .addScaledVector(right, cfg.targetRightShift || 0);
  const pos = target.clone().addScaledVector(forward, cfg.cameraDist);
  return { forward, right, up, target, pos };
}

export function computeBasisFromSnapshot(snapshot) {
  const posArr = Array.isArray(snapshot?.position) && snapshot.position.length >= 3
    ? snapshot.position
    : [0, 0, 50];
  const tgtArr = Array.isArray(snapshot?.target) && snapshot.target.length >= 3
    ? snapshot.target
    : [0, 0, 0];
  const upArr = Array.isArray(snapshot?.up) && snapshot.up.length >= 3
    ? snapshot.up
    : [0, 1, 0];

  const pos = new THREE.Vector3(
    Number.isFinite(posArr[0]) ? posArr[0] : 0,
    Number.isFinite(posArr[1]) ? posArr[1] : 0,
    Number.isFinite(posArr[2]) ? posArr[2] : 50
  );
  const target = new THREE.Vector3(
    Number.isFinite(tgtArr[0]) ? tgtArr[0] : 0,
    Number.isFinite(tgtArr[1]) ? tgtArr[1] : 0,
    Number.isFinite(tgtArr[2]) ? tgtArr[2] : 0
  );
  const forward = new THREE.Vector3().subVectors(pos, target);
  if (forward.lengthSq() < 1e-8) {
    forward.set(0, 0, 1);
    pos.copy(target).addScaledVector(forward, 50);
  } else {
    forward.normalize();
  }

  const rawUp = new THREE.Vector3(
    Number.isFinite(upArr[0]) ? upArr[0] : 0,
    Number.isFinite(upArr[1]) ? upArr[1] : 1,
    Number.isFinite(upArr[2]) ? upArr[2] : 0
  );
  if (rawUp.lengthSq() < 1e-8) {
    rawUp.set(0, 1, 0);
  } else {
    rawUp.normalize();
  }

  const right = new THREE.Vector3().crossVectors(rawUp, forward);
  if (right.lengthSq() < 1e-6) {
    const fallbackUp = Math.abs(forward.y) < 0.9
      ? new THREE.Vector3(0, 1, 0)
      : new THREE.Vector3(1, 0, 0);
    right.crossVectors(fallbackUp, forward);
  }
  right.normalize();
  const up = new THREE.Vector3().crossVectors(forward, right).normalize();
  return { forward, right, up, target, pos };
}

/**
 * Computes an upright ("leveled") camera `up` vector orthogonal to the current view axis
 * without altering camera position, orbit target, or view direction.
 */
export function levelUpVector(position, target, currentUp = [0, 1, 0]) {
  const pos = Array.isArray(position) ? position : [0, 0, 50];
  const tgt = Array.isArray(target) ? target : [0, 0, 0];
  const fx = (Number(pos[0]) || 0) - (Number(tgt[0]) || 0);
  const fy = (Number(pos[1]) || 0) - (Number(tgt[1]) || 0);
  const fz = (Number(pos[2]) || 0) - (Number(tgt[2]) || 0);
  const flen = Math.hypot(fx, fy, fz);
  const forward = flen > 1e-8 ? [fx / flen, fy / flen, fz / flen] : [0, 0, 1];

  const dotY = Math.abs(forward[1]);
  let refUp = dotY < 0.96 ? [0, 1, 0] : [0, 0, 1];
  if (dotY >= 0.96 && Array.isArray(currentUp) && currentUp.length >= 3) {
    const cz = Number(currentUp[2]) || 0;
    if (cz < -0.1) refUp = [0, 0, -1];
  }

  const d = refUp[0] * forward[0] + refUp[1] * forward[1] + refUp[2] * forward[2];
  let ux = refUp[0] - d * forward[0];
  let uy = refUp[1] - d * forward[1];
  let uz = refUp[2] - d * forward[2];
  let ulen = Math.hypot(ux, uy, uz);
  if (ulen < 1e-6) {
    ux = 1 - forward[0] * forward[0];
    uy = -forward[0] * forward[1];
    uz = -forward[0] * forward[2];
    ulen = Math.hypot(ux, uy, uz) || 1;
  }
  return [ux / ulen, uy / ulen, uz / ulen];
}

/**
 * Computes camera DOF `focusDistance` in Å, keeping a pinned 3D world focus point locked
 * across pan/rotate or tracking the orbit target when `focusWorldPoint` is null.
 */
export function computeDofFocusDistance(cameraPos, targetPos, focusWorldPoint = null) {
  const cx = Number(cameraPos?.[0]) || 0;
  const cy = Number(cameraPos?.[1]) || 0;
  const cz = Number(cameraPos?.[2]) || 0;
  const tx = Number(targetPos?.[0]) || 0;
  const ty = Number(targetPos?.[1]) || 0;
  const tz = Number(targetPos?.[2]) || 0;
  const dx = tx - cx;
  const dy = ty - cy;
  const dz = tz - cz;
  const targetDist = Math.hypot(dx, dy, dz);
  if (Array.isArray(focusWorldPoint) && focusWorldPoint.length >= 3 && targetDist > 1e-6) {
    const inv = 1 / targetDist;
    const vx = dx * inv;
    const vy = dy * inv;
    const vz = dz * inv;
    const px = (Number(focusWorldPoint[0]) || 0) - cx;
    const py = (Number(focusWorldPoint[1]) || 0) - cy;
    const pz = (Number(focusWorldPoint[2]) || 0) - cz;
    const proj = px * vx + py * vy + pz * vz;
    return Math.max(1.0, proj);
  }
  return Math.max(1.0, targetDist);
}

const STUDIO_FOG_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosition;
uniform mat4 uModelMatrix;
uniform mat4 uViewMatrix;
uniform mat4 uProjMatrix;
out vec3 vWorldPos;
void main() {
  vec4 wp = uModelMatrix * vec4(aPosition, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = uProjMatrix * uViewMatrix * wp;
}`;

const STUDIO_FOG_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
uniform vec3 uCamPos;
uniform vec3 uCamFwd;
uniform float uFocusDepth;
uniform float uClearHalfWidth;
uniform float uNearDepth;
uniform float uFarDepth;
uniform float uFrontIntensity;
uniform float uBackIntensity;
uniform int uSlabEnabled;
uniform float uSlabNear;
uniform float uSlabFar;
uniform int uApplyAtomSlice;
uniform int uClipPlaneCount;
uniform vec4 uClipPlanes[4];
uniform int uHasInvertedSlab;
uniform vec4 uInvSlabNeg;
uniform vec4 uInvSlabPos;
uniform int uSphereMode;
uniform vec4 uSphere;
uniform vec3 uFogColor;
uniform float uMeshOpacity;
out vec4 fragColor;
void main() {
  float eyeDepth = dot(vWorldPos - uCamPos, uCamFwd);
  if (eyeDepth <= 0.1) discard;
  if (uSlabEnabled == 1) {
    if (eyeDepth < uSlabNear - 1e-3 || eyeDepth > uSlabFar + 1e-3) discard;
  }
  if (uApplyAtomSlice == 1) {
    for (int i = 0; i < 4; i++) {
      if (i >= uClipPlaneCount) break;
      if (dot(vWorldPos, uClipPlanes[i].xyz) + uClipPlanes[i].w < -1e-4) discard;
    }
    if (uHasInvertedSlab == 1) {
      float dNeg = dot(vWorldPos, uInvSlabNeg.xyz) + uInvSlabNeg.w;
      float dPos = dot(vWorldPos, uInvSlabPos.xyz) + uInvSlabPos.w;
      if (dNeg < -1e-4 && dPos < -1e-4) discard;
    }
    if (uSphereMode == 1) {
      if (distance(vWorldPos, uSphere.xyz) < uSphere.w) discard;
    } else if (uSphereMode == 2) {
      if (distance(vWorldPos, uSphere.xyz) > uSphere.w) discard;
    }
  }
  float frontStart = uFocusDepth - uClearHalfWidth;
  float backStart = uFocusDepth + uClearHalfWidth;
  float alpha = 0.0;
  if (eyeDepth < frontStart) {
    if (uFrontIntensity > 0.0) {
      float span = max(0.5, frontStart - uNearDepth);
      float t = clamp((frontStart - eyeDepth) / span, 0.0, 1.0);
      alpha = uFrontIntensity * t * t * (3.0 - 2.0 * t);
    }
  } else if (eyeDepth > backStart) {
    if (uBackIntensity > 0.0) {
      float span = max(0.5, uFarDepth - backStart);
      float t = clamp((eyeDepth - backStart) / span, 0.0, 1.0);
      alpha = uBackIntensity * t * t * (3.0 - 2.0 * t);
    }
  }
  float a = clamp(alpha * uMeshOpacity, 0.0, 1.0);
  fragColor = vec4(uFogColor * a, a);
}`;

function computeWebGLFogProjectionMatrix(camera, outMat) {
  if (camera.isOrthographicCamera) {
    const zoom = camera.zoom || 1;
    const dx = (camera.right - camera.left) / (2 * zoom);
    const dy = (camera.top - camera.bottom) / (2 * zoom);
    const cx = (camera.right + camera.left) / 2;
    const cy = (camera.top + camera.bottom) / 2;
    return outMat.makeOrthographic(
      cx - dx,
      cx + dx,
      cy + dy,
      cy - dy,
      camera.near,
      camera.far,
      THREE.WebGLCoordinateSystem,
      false
    );
  }
  const near = camera.near;
  const fovRad = THREE.MathUtils.degToRad(camera.fov);
  const top = (near * Math.tan(0.5 * fovRad)) / (camera.zoom || 1);
  const height = 2 * top;
  const width = (camera.aspect || 1) * height;
  const left = -0.5 * width;
  return outMat.makePerspective(
    left,
    left + width,
    top,
    top - height,
    near,
    camera.far,
    THREE.WebGLCoordinateSystem,
    false
  );
}

function compileFogShaderProgram(gl, vsSrc, fsSrc) {
  const compile = (type, src) => {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) || 'compile error';
      gl.deleteShader(sh);
      throw new Error(`Studio fog shader error: ${log}`);
    }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, vsSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
  const program = gl.createProgram();
  if (!vs || !fs || !program) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    if (program) gl.deleteProgram(program);
    throw new Error('Failed to allocate Studio fog shader program');
  }
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program) || 'link error';
    gl.deleteProgram(program);
    throw new Error(`Studio fog program link error: ${log}`);
  }
  return program;
}

function extractFogPositionsArray(posAttr) {
  if (
    posAttr.array instanceof Float32Array &&
    !posAttr.isInterleavedBufferAttribute &&
    posAttr.itemSize === 3
  ) {
    return posAttr.array;
  }
  const out = new Float32Array(posAttr.count * 3);
  for (let i = 0; i < posAttr.count; i++) {
    out[i * 3] = posAttr.getX(i);
    out[i * 3 + 1] = posAttr.getY(i);
    out[i * 3 + 2] = posAttr.getZ(i);
  }
  return out;
}

export function createStudioHDRI(style = 'warm-studio', basis) {
  const tex = new ProceduralEquirectTexture(512, 256);
  const wDir = new THREE.Vector3();
  const keyDir = new THREE.Vector3(0.58, 0.50, 0.64).normalize();
  const rimDir = new THREE.Vector3(-0.46, 0.28, -0.84).normalize();
  const fillDir = new THREE.Vector3(-0.68, -0.18, 0.71).normalize();

  tex.generationCallback = (polar, _uv, _coord, color) => {
    wDir.setFromSpherical(polar);
    const sx = wDir.dot(basis.right);
    const sy = wDir.dot(basis.up);
    const sz = wDir.dot(basis.forward);

    const kDot = Math.max(0, sx * keyDir.x + sy * keyDir.y + sz * keyDir.z);
    const rDot = Math.max(0, sx * rimDir.x + sy * rimDir.y + sz * rimDir.z);
    const fDot = Math.max(0, sx * fillDir.x + sy * fillDir.y + sz * fillDir.z);

    if (style === 'sculpted-studio') {
      // Sculpted sculptural-clay HDRI: restrained lower hemisphere + soft upper dome so
      // deep binding pockets fall into rich natural GI Ambient Occlusion, paired with warm
      // rim/backlight energy that ignites subsurface scattering along thin pocket edges.
      const base = 0.16 + 0.24 * Math.max(0, sy + 0.15);
      let r = base * 1.02, g = base * 1.00, b = base * 0.98;
      if (sy > 0.72) {
        const s = Math.pow((sy - 0.72) / 0.28, 1.6) * 1.6;
        r += s * 1.02; g += s * 1.00; b += s * 0.97;
      }
      if (kDot > 0.84) {
        const s = Math.pow((kDot - 0.84) / 0.16, 2.2) * 5.8;
        r += s * 1.05; g += s * 1.00; b += s * 0.93;
      }
      if (rDot > 0.72) {
        const s = Math.pow((rDot - 0.72) / 0.28, 1.9) * 5.2;
        r += s * 1.18; g += s * 0.96; b += s * 0.78;
      }
      if (fDot > 0.80) {
        const s = Math.pow((fDot - 0.80) / 0.20, 2.0) * 1.2;
        r += s * 0.90; g += s * 0.96; b += s * 1.08;
      }
      color.setRGB(r, g, b);
    } else if (style === 'light-lab') {
      const base = 0.78 + 0.24 * Math.max(0, sy);
      let r = base * 0.99, g = base * 0.995, b = base * 1.015;
      if (sy > 0.68) {
        const s = Math.pow((sy - 0.68) / 0.32, 1.4) * 2.4;
        r += s; g += s; b += s;
      }
      if (kDot > 0.76) {
        const s = Math.pow((kDot - 0.76) / 0.24, 1.9) * 2.8;
        r += s * 1.03; g += s * 1.00; b += s * 0.96;
      }
      if (rDot > 0.74) {
        const s = Math.pow((rDot - 0.74) / 0.26, 2.0) * 3.4;
        r += s * 0.92; g += s * 1.05; b += s * 1.02;
      }
      if (fDot > 0.78) {
        const s = Math.pow((fDot - 0.78) / 0.22, 2.0) * 1.4;
        r += s * 0.94; g += s * 0.98; b += s * 1.06;
      }
      color.setRGB(r, g, b);
    } else if (style === 'dark-jewel') {
      const bg = 0.08 + 0.09 * Math.max(0, sy + 0.35);
      let r = bg * 0.88, g = bg * 0.96, b = bg * 1.18;
      if (sy > 0.76) {
        const s = Math.pow((sy - 0.76) / 0.24, 1.3) * 5.8;
        r += s * 0.96; g += s * 0.99; b += s * 1.06;
      }
      if (rDot > 0.68) {
        const s = Math.pow((rDot - 0.68) / 0.32, 2.0) * 8.5;
        r += s * 0.90; g += s * 1.02; b += s * 1.25;
      }
      if (kDot > 0.78) {
        const s = Math.pow((kDot - 0.78) / 0.22, 1.8) * 6.8;
        r += s * 1.06; g += s * 0.99; b += s * 0.92;
      }
      if (fDot > 0.78) {
        const s = Math.pow((fDot - 0.78) / 0.22, 2.0) * 3.2;
        r += s * 0.85; g += s * 0.96; b += s * 1.15;
      }
      color.setRGB(r, g, b);
    } else {
      const bg = 0.22 + 0.18 * Math.max(0, sy + 0.25);
      let r = bg * 1.04, g = bg * 1.01, b = bg * 0.98;
      if (sy > 0.68) {
        const s = Math.pow((sy - 0.68) / 0.32, 1.4) * 4.0;
        r += s * 1.02; g += s * 0.99; b += s * 0.95;
      }
      if (rDot > 0.66) {
        const s = Math.pow((rDot - 0.66) / 0.34, 1.8) * 10.5;
        r += s * 1.28; g += s * 0.82; b += s * 0.52;
      }
      if (kDot > 0.76) {
        const s = Math.pow((kDot - 0.76) / 0.24, 1.8) * 5.2;
        r += s * 0.98; g += s * 1.00; b += s * 1.06;
      }
      if (fDot > 0.76) {
        const s = Math.pow((fDot - 0.76) / 0.24, 2.0) * 2.4;
        r += s * 0.92; g += s * 0.98; b += s * 1.10;
      }
      color.setRGB(r, g, b);
    }
  };
  tex.update();
  return tex;
}

export function makeMaterialSet(preset) {
  if (preset === 'waxy-sss') {
    const surface = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xffe4d6),
      roughness: 0.30,
      metalness: 0.0,
      ior: 1.38,
      transmission: 1.0,
      thickness: 6.5,
      attenuationDistance: 1.85,
      attenuationColor: new THREE.Color(0xd64530),
      clearcoat: 0.34,
      clearcoatRoughness: 0.18,
    });
    surface.scatterStrength = 0.90;
    surface.multiscatterColor = new THREE.Color(0xffb599);
    surface.scatterAnisotropy = 0.36;

    const cartoonA = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xdde6f0),
      roughness: 0.34,
      metalness: 0.0,
      clearcoat: 0.30,
      clearcoatRoughness: 0.20,
    });
    const cartoonB = cartoonA;

    const ligandMat = (elem) => {
      const palette = {
        C: 0xe2ad44,
        N: 0x3b82f6,
        O: 0xe11d48,
        S: 0xfacc15,
      };
      return new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(palette[elem] ?? 0xe2ad44),
        metalness: 0.96,
        roughness: 0.16,
        clearcoat: 0.38,
        clearcoatRoughness: 0.10,
      });
    };

    const pocketMat = (elem) => new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(elem === 'C' ? 0xd8e0ea : (CPK_COLORS[elem] ?? 0x94a3b8)),
      roughness: 0.30,
      metalness: 0.12,
      clearcoat: 0.20,
    });

    const hbondMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0x38bdf8),
      emissive: new THREE.Color(0x38bdf8),
      emissiveIntensity: 1.8,
      roughness: 0.25,
    });

    return {
      hdri: 'warm-studio',
      bgColor: 0x161b23,
      envIntensity: 0.92,
      showSurface: true,
      surfaceShadow: true,
      showCartoonA: true,
      showCartoonB: false,
      fStop: 10.0,
      toneMapping: THREE.ACESFilmicToneMapping,
      exposure: 0.98,
      surface, cartoonA, cartoonB, ligandMat, pocketMat, hbondMat,
      lights: [
        { studioPos: [28, 32, 30], color: 0xfff8f0, intensity: 4.8, w: 20, h: 20 },
        { studioPos: [-22, 14, -36], color: 0xff8a47, intensity: 15.0, w: 26, h: 26 },
        { studioPos: [-24, -12, 26], color: 0xcfe4ff, intensity: 2.2, w: 20, h: 20 },
      ],
    };
  }

  if (preset === 'frosted-glass') {
    const surface = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xf0f9ff),
      roughness: 0.12,
      metalness: 0.0,
      ior: 1.24,
      transmission: 0.98,
      thickness: 3.5,
      attenuationDistance: 10.0,
      attenuationColor: new THREE.Color(0x7dd3fc),
      clearcoat: 1.0,
      clearcoatRoughness: 0.03,
    });

    const cartoonA = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xcbd5e1),
      roughness: 0.24,
      metalness: 0.80,
      clearcoat: 0.42,
      clearcoatRoughness: 0.14,
    });
    const cartoonB = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0x8ea3b8),
      roughness: 0.26,
      metalness: 0.72,
    });

    const ligandMat = (elem) => {
      const palette = {
        C: 0xf2b086,
        N: 0x60a5fa,
        O: 0xf43f5e,
        S: 0xfacc15,
      };
      return new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(palette[elem] ?? 0xf2b086),
        metalness: 0.98,
        roughness: 0.09,
        clearcoat: 0.55,
        clearcoatRoughness: 0.05,
      });
    };

    const pocketMat = (elem) => new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(elem === 'C' ? 0xb8c5d6 : (CPK_COLORS[elem] ?? 0x94a3b8)),
      metalness: 0.78,
      roughness: 0.20,
    });

    const hbondMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0x7dd3fc),
      emissive: new THREE.Color(0x38bdf8),
      emissiveIntensity: 2.6,
      roughness: 0.2,
    });

    return {
      hdri: 'dark-jewel',
      bgColor: 0x101824,
      envIntensity: 1.18,
      showSurface: true,
      surfaceShadow: false,
      showCartoonA: true,
      showCartoonB: true,
      fStop: 12.0,
      toneMapping: THREE.ACESFilmicToneMapping,
      exposure: 1.08,
      surface, cartoonA, cartoonB, ligandMat, pocketMat, hbondMat,
      lights: [
        { studioPos: [28, 32, 28], color: 0xeef7ff, intensity: 8.0, w: 20, h: 20 },
        { studioPos: [-26, 16, -34], color: 0x7dd3fc, intensity: 12.0, w: 26, h: 26 },
        { studioPos: [-16, -24, 24], color: 0xffd2b3, intensity: 4.5, w: 20, h: 20 },
      ],
    };
  }

  if (preset === 'jade-sss') {
    const surface = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xd2ffee),
      roughness: 0.16,
      metalness: 0.0,
      ior: 1.46,
      transmission: 1.0,
      thickness: 6.0,
      attenuationDistance: 2.0,
      attenuationColor: new THREE.Color(0x056b49),
      clearcoat: 0.85,
      clearcoatRoughness: 0.05,
    });
    surface.scatterStrength = 0.84;
    surface.multiscatterColor = new THREE.Color(0x5eead4);
    surface.scatterAnisotropy = 0.26;

    const cartoonA = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0x8fa1b5),
      roughness: 0.26,
      metalness: 0.52,
      clearcoat: 0.45,
      clearcoatRoughness: 0.12,
    });
    const cartoonB = cartoonA;

    const ligandMat = (elem) => {
      const palette = {
        C: 0xd07742,
        N: 0x1d4ed8,
        O: 0xc81e1e,
        S: 0xd97706,
      };
      return new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(palette[elem] ?? 0xd07742),
        metalness: 0.96,
        roughness: 0.15,
        clearcoat: 0.42,
        clearcoatRoughness: 0.08,
      });
    };

    const pocketMat = (elem) => new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(elem === 'C' ? 0xb6c4d4 : (CPK_COLORS[elem] ?? 0x94a3b8)),
      metalness: elem === 'C' ? 0.65 : 0.25,
      roughness: 0.24,
    });

    const hbondMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0x0284c7),
      emissive: new THREE.Color(0x0ea5e9),
      emissiveIntensity: 0.9,
      roughness: 0.3,
    });

    return {
      hdri: 'light-lab',
      bgColor: 0xf1f4f8,
      envIntensity: 0.98,
      showSurface: true,
      surfaceShadow: true,
      showCartoonA: true,
      showCartoonB: false,
      fStop: 14.0,
      toneMapping: THREE.ACESFilmicToneMapping,
      exposure: 0.98,
      surface, cartoonA, cartoonB, ligandMat, pocketMat, hbondMat,
      lights: [
        { studioPos: [24, 32, 30], color: 0xffffff, intensity: 5.2, w: 22, h: 22 },
        { studioPos: [-24, 16, -34], color: 0xa7f3d0, intensity: 11.5, w: 26, h: 26 },
      ],
    };
  }

  if (preset === 'chimerax-porcelain') {
    const surface = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xeef3f8),
      roughness: 0.48,
      metalness: 0.0,
      ior: 1.0,
      transmission: 0.80,
      thickness: 0.0,
      transparent: true,
      opacity: 0.24,
    });

    const cartoonA = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0x4e8aa6),
      roughness: 0.44,
      metalness: 0.0,
      clearcoat: 0.14,
      clearcoatRoughness: 0.32,
    });
    const cartoonB = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(0xd49b6a),
      roughness: 0.44,
      metalness: 0.0,
      clearcoat: 0.14,
      clearcoatRoughness: 0.32,
    });

    const ligandMat = (elem) => {
      const palette = {
        C: 0x0ea56c,
        N: 0x2563eb,
        O: 0xdc2626,
        S: 0xd97706,
      };
      return new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(palette[elem] ?? 0x0ea56c),
        roughness: 0.26,
        metalness: 0.08,
        clearcoat: 0.38,
        clearcoatRoughness: 0.18,
      });
    };

    const pocketMat = (elem) => new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(elem === 'C' ? 0xb4c2d0 : (CPK_COLORS[elem] ?? 0x64748b)),
      roughness: 0.38,
      metalness: 0.0,
    });

    const hbondMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(0x0284c7),
      roughness: 0.32,
    });

    return {
      hdri: 'light-lab',
      bgColor: 0xf8fafc,
      envIntensity: 1.08,
      showSurface: true,
      surfaceShadow: false,
      showCartoonA: true,
      showCartoonB: true,
      fStop: 32.0,
      toneMapping: THREE.NeutralToneMapping,
      exposure: 1.02,
      surface, cartoonA, cartoonB, ligandMat, pocketMat, hbondMat,
      lights: [
        { studioPos: [26, 34, 32], color: 0xffffff, intensity: 5.5, w: 28, h: 28 },
        { studioPos: [-28, 16, 22], color: 0xf0f6ff, intensity: 3.2, w: 24, h: 24 },
      ],
    };
  }

  // Preset 5: 'gold-obsidian'
  const surface = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(0x2c3340),
    roughness: 0.24,
    metalness: 0.88,
    clearcoat: 0.72,
    clearcoatRoughness: 0.10,
  });

  const cartoonA = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(0xe5b454),
    roughness: 0.19,
    metalness: 0.96,
    clearcoat: 0.35,
    clearcoatRoughness: 0.12,
  });
  const cartoonB = surface;

  const ligandMat = (elem) => {
    if (elem === 'C') {
      return new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(0xfff0f4),
        roughness: 0.05,
        metalness: 0.0,
        ior: 1.65,
        transmission: 0.96,
        thickness: 2.0,
        attenuationDistance: 1.8,
        attenuationColor: new THREE.Color(0xf43f5e),
        dispersion: 0.06,
        clearcoat: 1.0,
        clearcoatRoughness: 0.02,
      });
    }
    return new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(elem === 'N' ? 0x38bdf8 : (elem === 'O' ? 0xfb7185 : 0xfde047)),
      metalness: 0.95,
      roughness: 0.12,
      clearcoat: 0.6,
    });
  };

  const pocketMat = (elem) => new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(elem === 'C' ? 0xe6c47e : (CPK_COLORS[elem] ?? 0x94a3b8)),
    metalness: 0.92,
    roughness: 0.20,
  });

  const hbondMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(0xfde68a),
    emissive: new THREE.Color(0xfbbf24),
    emissiveIntensity: 2.8,
    roughness: 0.2,
  });

  return {
    hdri: 'dark-jewel',
    bgColor: 0x0d1118,
    envIntensity: 1.20,
    showSurface: true,
    surfaceShadow: true,
    showCartoonA: true,
    showCartoonB: false,
    fStop: 9.0,
    toneMapping: THREE.ACESFilmicToneMapping,
    exposure: 1.10,
    surface, cartoonA, cartoonB, ligandMat, pocketMat, hbondMat,
    lights: [
      { studioPos: [26, 30, 30], color: 0xfff3de, intensity: 8.5, w: 20, h: 20 },
      { studioPos: [-26, 16, -34], color: 0xffc078, intensity: 12.5, w: 26, h: 26 },
      { studioPos: [-20, -22, 26], color: 0x93c5fd, intensity: 5.0, w: 22, h: 22 },
    ],
  };
}

function countSceneTriangles(root) {
  let tris = 0;
  root.traverse((obj) => {
    if (obj.isMesh && obj.visible && obj.geometry) {
      const g = obj.geometry;
      tris += g.index ? g.index.count / 3 : g.attributes.position.count / 3;
    }
  });
  return Math.round(tris);
}

function disposeGeometryMap(map) {
  if (!map) return;
  for (const geo of map.values()) {
    if (geo.boundsTree) geo.boundsTree = null;
    geo.dispose();
  }
}

export class StudioEngine {
  constructor() {
    this.canvas = null;
    this.renderer = null;
    this.renderBackend = 'webgpu';
    this.fallbackReason = null;
    this.pathTracer = null;
    this.denoiser = null;
    this.scene = null;
    this.camera = null;
    this.controls = null;
    this._pmremGenerator = null;
    this._activeEnvPMREM = null;
    this._webglNeedsRender = false;
    this._logicalWidth = 0;
    this._logicalHeight = 0;
    this._onContextLost = null;
    this._onContextRestored = null;

    this.complexKey = '2HYY';
    this.presetKey = 'active-scene';
    this.sceneAppearance = createDefaultSceneAppearance();
    this.maxSamples = 96;
    this.useOidn = true;

    this.cachedBundles = new Map();
    this.activeSceneGroup = null;
    this.activeLigandGroup = null;
    this.activeLights = [];
    this.activeEnvTex = null;
    this.activeMatSet = null;
    this.activeBasis = null;
    this._lastEnvBasisForward = null;
    this._lastEnvBasisUp = null;
    this.lightsPinnedToWorld = false;
    this.trackOrbitCenterFocus = true;
    this.focusWorldPoint = null;

    this._labelLayerEl = null;
    this._overlayLabels = {
      residueLabels: [],
      measurements: [],
      style: 'halo',
      fontSize: 12,
      color: '#16202e',
      visible: true,
    };

    this.stage = 'init';
    this.complete = false;
    this.latestSamples = null;
    this.triangles = 0;
    this.geometryBuildMs = 0;
    this.bvhInitMs = 0;
    this.renderStartMs = 0;
    this.renderCompletedMs = null;
    this.oidnProgress = 0;
    this.oidnComplete = false;
    this.oidnError = null;

    this.poseInfo = null;
    this.surfaceMetrics = null;
    this._surfaceProvider = null;
    this._activeCenteredLigandCoords = null;
    this._activeLigandId = null;
    this.deviceLostCount = 0;
    this.lastDeviceLostReason = null;
    this.lastGpuError = null;
    this.gpuDiagnostics = null;

    this._rafId = null;
    this._fixedSize = false;
    this._onUpdate = null;
    this._onError = null;
    this._sceneBusy = false;
    this._sceneChain = Promise.resolve();
    this._pendingPose = null;
    this._poseDrainPromise = null;
    this._pendingAppearance = null;
    this._appearanceDrainPromise = null;
    this._suppressControlsChange = false;
    this._renderTickCount = 0;
    this._pointerDragging = false;
    this._wheelActive = false;
    this._wheelSettleTimer = null;
    this._pendingCameraSettle = false;
    this._needsDragRasterRender = false;
    this._webgpuRasterSupported = true;
    this._cameraEpoch = 0;
    this._ptRenderEpoch = 0;
    this._levelAnim = null;
    this._disposed = false;

    this._perspCamera = null;
    this._orthoCamera = null;
    this._fogOverlayCanvas = null;
    this._fogGl = null;
    this._fogGlState = null;
    this._fogGlUnavailable = false;
    this._fogProjMat = new THREE.Matrix4();
    this._onFogContextLost = null;
    this._onFogContextRestored = null;
    this._clippedMeshClones = [];
    this._sliceRebuildTimer = null;
    this._lastViewForward = null;
    this._onViewOpticsSync = null;
  }

  async init({
    canvas,
    labelLayer = null,
    weightsBaseUrl = './weights',
    useOidn = true,
    maxSamples = 96,
    width = 0,
    height = 0,
    dynamicLowRes = true,
    adaptiveBudgetTargetMs = 18,
    preferWebGL = false,
    webglRendererFactory = null,
    onUpdate,
    onError,
    onViewOpticsSync = null,
  }) {
    this.canvas = canvas;
    this._labelLayerEl = labelLayer || null;
    this.useOidn = useOidn;
    this.maxSamples = maxSamples;
    this._onUpdate = onUpdate || null;
    this._onError = onError || null;
    this._onViewOpticsSync = typeof onViewOpticsSync === 'function' ? onViewOpticsSync : null;

    const rect = canvas.getBoundingClientRect?.() || {};
    const w = width || Math.max(320, Math.round(rect.width || globalThis.innerWidth || 960));
    const h = height || Math.max(240, Math.round(rect.height || globalThis.innerHeight || 640));
    this._fixedSize = Boolean(width && height);
    this._logicalWidth = w;
    this._logicalHeight = h;
    canvas.width = w;
    canvas.height = h;
    if (this._fixedSize && canvas.style) {
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }

    let fallbackReason = null;
    let adapter = null;
    if (preferWebGL) {
      fallbackReason = 'Forced WebGL2 PBR studio backend via studioBackend=webgl2.';
    } else if (typeof navigator === 'undefined' || !navigator.gpu) {
      fallbackReason = 'WebGPU API (navigator.gpu) is unavailable in this browser/WebView.';
    } else {
      try {
        adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) {
          fallbackReason = 'No WebGPU GPU adapter found.';
        }
      } catch (err) {
        fallbackReason = err?.message || String(err) || 'WebGPU adapter request failed.';
      }
    }

    if (!fallbackReason && adapter) {
      const info = adapter.info || {};
      const featuresList = adapter.features ? [...adapter.features] : [];
      const limits = adapter.limits || {};

      this.gpuDiagnostics = {
        backend: 'webgpu',
        fallbackReason: null,
        adapterName: info.description || info.device || info.vendor || 'WebGPU Adapter',
        vendor: info.vendor || 'unknown',
        architecture: info.architecture || 'unknown',
        device: info.device || 'unknown',
        description: info.description || '',
        hasShaderF16: Boolean(adapter.features?.has('shader-f16')),
        hasSubgroups: Boolean(adapter.features?.has('subgroups')),
        hasTimestampQuery: Boolean(adapter.features?.has('timestamp-query')),
        features: featuresList,
        limits: {
          maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize ?? 0,
          maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize ?? 0,
          maxTextureDimension2D: limits.maxTextureDimension2D ?? 0,
          maxBufferSize: limits.maxBufferSize ?? 0,
        },
        crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
      };

      const requiredLimits = {};
      if ((limits.maxStorageBufferBindingSize ?? 0) > 134217728) {
        requiredLimits.maxStorageBufferBindingSize = Math.min(limits.maxStorageBufferBindingSize, 536870912);
      }
      if ((limits.maxBufferSize ?? 0) > 268435456) {
        requiredLimits.maxBufferSize = Math.min(limits.maxBufferSize, 1073741824);
      }

      const createAndInitRenderer = async (withLimits) => {
        const opts = {
          canvas,
          antialias: false,
          preserveDrawingBuffer: true,
          trackTimestamp: true,
          powerPreference: 'high-performance',
        };
        if (withLimits && Object.keys(requiredLimits).length > 0) {
          opts.requiredLimits = requiredLimits;
        }
        const renderer = new THREE.WebGPURenderer(opts);
        renderer.setPixelRatio(1);
        renderer.setSize(w, h, false);
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        await renderer.init();
        return renderer;
      };

      try {
        try {
          this.renderer = await createAndInitRenderer(true);
        } catch (err) {
          if (Object.keys(requiredLimits).length === 0) throw err;
          console.warn('[StudioEngine] Retrying WebGPURenderer without elevated requiredLimits:', err);
          this.renderer = await createAndInitRenderer(false);
        }
        this.renderBackend = 'webgpu';
        this.fallbackReason = null;

        const gpuDevice = this.renderer.backend?.device;
        const deviceLimits = gpuDevice?.limits;
        this.gpuDiagnostics.limits = {
          maxStorageBufferBindingSize:
            deviceLimits?.maxStorageBufferBindingSize ?? limits.maxStorageBufferBindingSize ?? 0,
          maxComputeWorkgroupStorageSize:
            deviceLimits?.maxComputeWorkgroupStorageSize ?? limits.maxComputeWorkgroupStorageSize ?? 0,
          maxTextureDimension2D:
            deviceLimits?.maxTextureDimension2D ?? limits.maxTextureDimension2D ?? 0,
          maxBufferSize: deviceLimits?.maxBufferSize ?? limits.maxBufferSize ?? 0,
        };

        if (gpuDevice?.lost) {
          gpuDevice.lost.then((lostInfo) => {
            this.deviceLostCount += 1;
            this.lastDeviceLostReason = lostInfo?.message || lostInfo?.reason || 'device lost';
            this._emitUpdate();
          });
        }
        if (typeof gpuDevice?.addEventListener === 'function') {
          gpuDevice.addEventListener('uncapturederror', (ev) => {
            const msg = ev?.error?.message || String(ev?.error || 'WebGPU uncaptured error');
            if (msg !== this.lastGpuError) {
              this.lastGpuError = msg;
              this._onError?.(new Error(`WebGPU error: ${msg}`));
              this._emitUpdate();
            }
          });
        }
      } catch (err) {
        this.renderer = null;
        fallbackReason = err?.message || String(err) || 'WebGPU renderer initialization failed.';
      }
    }

    if (fallbackReason || !this.renderer) {
      await this._initWebGL2Fallback({
        canvas,
        w,
        h,
        fallbackReason,
        webglRendererFactory,
      });
    }

    this.scene = new THREE.Scene();
    const initVo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
    this._perspCamera = new PhysicalCamera(initVo.fovDeg, w / h, 0.2, 500);
    this._perspCamera.apertureBlades = 7;
    const initHalfH = initVo.orthoScale * 0.5;
    const initAspect = w / Math.max(1, h);
    this._orthoCamera = new THREE.OrthographicCamera(
      -initHalfH * initAspect,
      initHalfH * initAspect,
      initHalfH,
      -initHalfH,
      0.2,
      500
    );
    this.camera = initVo.projection === 'orthographic' ? this._orthoCamera : this._perspCamera;

    if (
      typeof document !== 'undefined' &&
      typeof document.createElement === 'function' &&
      canvas?.parentElement
    ) {
      const fogCanvas = document.createElement('canvas');
      fogCanvas.className = 'kite-studio-fog-overlay';
      Object.assign(fogCanvas.style, {
        position: 'absolute',
        inset: '0',
        width: '100%',
        height: '100%',
        pointerEvents: 'none',
        zIndex: '2',
        opacity: '0',
      });
      if (this._labelLayerEl && this._labelLayerEl.parentElement === canvas.parentElement) {
        canvas.parentElement.insertBefore(fogCanvas, this._labelLayerEl);
      } else {
        canvas.parentElement.appendChild(fogCanvas);
      }
      this._fogOverlayCanvas = fogCanvas;
      this._fogGl = null;
      this._fogGlState = null;
      this._fogGlUnavailable = false;
      if (typeof fogCanvas.addEventListener === 'function') {
        this._onFogContextLost = (ev) => {
          ev?.preventDefault?.();
          this._resetFogWebGLState();
        };
        this._onFogContextRestored = () => {
          this._resetFogWebGLState();
          if (!this._disposed) this._renderStudioFogOverlay();
        };
        fogCanvas.addEventListener('webglcontextlost', this._onFogContextLost);
        fogCanvas.addEventListener('webglcontextrestored', this._onFogContextRestored);
      }
    }

    this._onControlsChange = () => {
      if (this._suppressControlsChange || this._sceneBusy) return;
      this._cameraEpoch += 1;
      const curVo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
      if (this.camera?.isOrthographicCamera && Math.abs(this.camera.zoom - 1) > 1e-4) {
        const nextOrtho = Math.max(6, Math.min(240, Math.round((curVo.orthoScale / this.camera.zoom) * 10) / 10));
        this.camera.zoom = 1;
        this.sceneAppearance = normalizeSceneAppearance({
          ...this.sceneAppearance,
          viewOptics: { ...curVo, orthoScale: nextOrtho },
        });
        this._syncCameraProjectionParams(this.sceneAppearance.viewOptics);
        this._onViewOpticsSync?.({ ...this.sceneAppearance.viewOptics });
      }
      this._syncCameraFocusDistance();
      const snap = this.getCameraSnapshot();
      if (snap) {
        this.activeBasis = computeBasisFromSnapshot(snap);
        if (this.activeMatSet && !this.lightsPinnedToWorld) {
          this._updateLightTransformsForBasis(this.activeBasis);
        }
      }
      this._renderStudioOverlayLabels();
      this._renderStudioFogOverlay();
      if (this.renderBackend === 'webgl2') {
        this._requestWebGLRender();
        return;
      }
      if (this.triangles > 0 && this.pathTracer?.scene && this.pathTracer._cameraRayFnHandle) {
        if (this._pointerDragging || this._wheelActive) {
          this._needsDragRasterRender = true;
          this._pendingCameraSettle = true;
        } else {
          this._settleWebgpuCamera();
        }
      }
    };

    this._initTrackballControls(canvas);
    this._bindCanvasInteractionListeners(canvas);

    if (this.renderBackend === 'webgpu') {
      this.pathTracer = new WebGPUPathTracer(this.renderer);
      this.pathTracer.maxBounces = 10;
      this.pathTracer.maxTransparentBounces = 16;
      this.pathTracer.maxSubsurfaceBounces = 128;
      this.pathTracer.maxSamples = maxSamples;
      this.pathTracer.clampIndirect = 8;
      this.pathTracer.filterGlossyFactor = 0.8;
      this.pathTracer.transmissiveBackground = TRANSMISSIVE_BACKGROUND_ENVIRONMENT;
      this.pathTracer.dynamicLowRes = dynamicLowRes;
      this.pathTracer.adaptiveFrameBudget = true;
      this.pathTracer.targetFrameTime = adaptiveBudgetTargetMs;
      this.pathTracer.setRandom(RANDOM_SOBOL);

      if (useOidn) {
        const base = weightsBaseUrl.replace(/\/$/, '');
        this.denoiser = new OIDNDenoiser({
          initUNetFromURL,
          auxWeightsUrl: `${base}/rt_hdr_alb_nrm.tza`,
          colorWeightsUrl: `${base}/rt_hdr_small.tza`,
          useAuxiliaryBuffers: true,
        });
        this.denoiser.addEventListener('progress', (e) => {
          if (
            this._pointerDragging ||
            this._wheelActive ||
            this._pendingCameraSettle ||
            this._ptRenderEpoch !== this._cameraEpoch
          ) {
            return;
          }
          this.oidnProgress = e.progress ?? 0;
          this.oidnComplete = this.denoiser.complete;
          this._emitUpdate();
        });
        this.denoiser.addEventListener('error', (e) => {
          this.oidnError = String(e.error?.message || e.error || 'OIDN error');
          this._onError?.(e.error);
          this._emitUpdate();
        });
        this.pathTracer.setDenoiser(this.denoiser);
      }

      this.pathTracer.addEventListener('progress', (ev) => {
        if (
          this.triangles === 0 ||
          this._pointerDragging ||
          this._wheelActive ||
          this._pendingCameraSettle ||
          this._ptRenderEpoch !== this._cameraEpoch
        ) {
          return;
        }
        this.stage = ev.stage;
        if (ev.samples) this.latestSamples = ev.samples;
        if (this.denoiser) {
          this.oidnComplete = this.denoiser.complete;
        }
        this._emitUpdate();
      });
      this.pathTracer.addEventListener('complete', () => {
        if (
          this.triangles === 0 ||
          this._pointerDragging ||
          this._wheelActive ||
          this._pendingCameraSettle ||
          this._ptRenderEpoch !== this._cameraEpoch
        ) {
          return;
        }
        this.complete = true;
        this.stage = 'complete';
        this.renderCompletedMs = this.renderStartMs
          ? Math.round(performance.now() - this.renderStartMs)
          : 0;
        if (this.denoiser) {
          this.oidnComplete = this.denoiser.complete;
        }
        this._emitUpdate();
      });
    }

    if (typeof requestAnimationFrame === 'function') {
      const tick = () => {
        this._rafId = requestAnimationFrame(tick);
        if (this._disposed || this._sceneBusy) {
          return;
        }
        this._stepLevelAnimation();
        this.controls?.update?.();

        if (this.renderBackend === 'webgl2') {
          if (this._webglNeedsRender && this.activeSceneGroup) {
            this._renderTickCount += 1;
            this._renderWebGLNow();
          }
          return;
        }
        if (!this.pathTracer?.scene || this.triangles === 0) {
          return;
        }
        if (this._pointerDragging || this._wheelActive) {
          if (this._needsDragRasterRender && this._webgpuRasterSupported && this.activeSceneGroup) {
            this._needsDragRasterRender = false;
            this._renderTickCount += 1;
            this._renderWebgpuDragRaster();
          } else if (!this._webgpuRasterSupported) {
            if (this._pendingCameraSettle) {
              this._pendingCameraSettle = false;
              this._settleWebgpuCamera();
            }
            this._renderTickCount += 1;
            this.pathTracer.renderSample();
          }
          return;
        }
        if (this._pendingCameraSettle) {
          this._flushInteractionSettle();
        }
        this._renderTickCount += 1;
        this.pathTracer.renderSample();
      };
      tick();
    }
  }

  _initTrackballControls(canvas, targetVec = null) {
    if (!canvas) return;
    if (this.controls) {
      this.controls.removeEventListener?.('change', this._onControlsChange);
      this.controls.dispose?.();
      this.controls = null;
    }
    const prevSuppress = this._suppressControlsChange;
    this._suppressControlsChange = true;
    try {
      const savedPos = this.camera.position.clone();
      const savedUp = this.camera.up.clone();
      const hasDomEnv =
        typeof window !== 'undefined' &&
        Boolean(canvas?.ownerDocument?.documentElement);
      const controls = hasDomEnv
        ? new TrackballControls(this.camera, canvas)
        : {
            target: new THREE.Vector3(),
            staticMoving: true,
            rotateSpeed: 2.4,
            zoomSpeed: 1.2,
            panSpeed: 0.8,
            minDistance: 2.0,
            maxDistance: 400.0,
            keys: ['', '', ''],
            mouseButtons: {},
            update: () => {
              this.camera.lookAt(controls.target);
            },
            handleResize: () => {},
            addEventListener: () => {},
            removeEventListener: () => {},
            dispose: () => {},
          };
      controls.staticMoving = true;
      controls.rotateSpeed = 2.4;
      controls.zoomSpeed = 1.2;
      controls.panSpeed = 0.8;
      controls.minDistance = 2.0;
      controls.maxDistance = 400.0;
      controls.keys = ['', '', ''];
      controls.mouseButtons = {
        LEFT: THREE.MOUSE.ROTATE,
        MIDDLE: THREE.MOUSE.PAN,
        RIGHT: THREE.MOUSE.PAN,
      };
      if (targetVec) {
        controls.target.copy(targetVec);
      }
      this.camera.up.copy(savedUp);
      this.camera.position.copy(savedPos);
      this.camera.lookAt(controls.target);
      controls.handleResize?.();
      controls.update();
      controls.addEventListener('change', this._onControlsChange);
      this.controls = controls;
    } finally {
      this._suppressControlsChange = prevSuppress;
    }
  }

  _bindCanvasInteractionListeners(canvas) {
    if (!canvas || typeof canvas.addEventListener !== 'function') return;
    const doc = canvas.ownerDocument || (typeof document !== 'undefined' ? document : null);
    this._canvasDoc = doc;

    this._onCanvasPointerDown = (ev) => {
      this._levelAnim = null;
      this._pointerDragging = true;
      if (this.controls?.mouseButtons) {
        this.controls.mouseButtons.LEFT = ev?.shiftKey ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
      }
    };
    this._onDocPointerUp = () => {
      if (this.controls?.mouseButtons) {
        this.controls.mouseButtons.LEFT = THREE.MOUSE.ROTATE;
      }
      if (!this._pointerDragging) return;
      this._pointerDragging = false;
      if (!this._wheelActive && this._pendingCameraSettle) {
        this._flushInteractionSettle();
      } else if (!this._wheelActive) {
        this._scheduleViewSliceRebuildOnSettle();
      }
    };
    this._onCanvasWheel = () => {
      this._levelAnim = null;
      this._wheelActive = true;
      if (this._wheelSettleTimer) {
        clearTimeout(this._wheelSettleTimer);
      }
      this._wheelSettleTimer = setTimeout(() => {
        this._wheelSettleTimer = null;
        this._wheelActive = false;
        if (!this._pointerDragging && this._pendingCameraSettle) {
          this._flushInteractionSettle();
        } else if (!this._pointerDragging) {
          this._scheduleViewSliceRebuildOnSettle();
        }
      }, 120);
    };

    canvas.addEventListener('pointerdown', this._onCanvasPointerDown, { capture: true });
    canvas.addEventListener('wheel', this._onCanvasWheel, { capture: true, passive: true });
    if (doc && typeof doc.addEventListener === 'function') {
      doc.addEventListener('pointerup', this._onDocPointerUp, { capture: true });
      doc.addEventListener('pointercancel', this._onDocPointerUp, { capture: true });
    }
  }

  _syncCameraFocusDistance() {
    if (!this.camera || !this.controls) return;
    const vo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
    const focusPt =
      !this.trackOrbitCenterFocus && Array.isArray(this.focusWorldPoint)
        ? this.focusWorldPoint
        : null;
    const baseDist = computeDofFocusDistance(
      [this.camera.position.x, this.camera.position.y, this.camera.position.z],
      [this.controls.target.x, this.controls.target.y, this.controls.target.z],
      focusPt
    );
    const focusDist = Math.max(0.5, baseDist + (focusPt ? 0 : vo.focusOffset));
    if (this._perspCamera) {
      this._perspCamera.focusDistance = focusDist;
      this._perspCamera.fStop = vo.dofEnabled ? vo.dofFStop : (this.activeMatSet?.fStop ?? 16.0);
    }
    if (this.camera && 'focusDistance' in this.camera) {
      this.camera.focusDistance = focusDist;
    }
  }

  _getProteinRigAnchorAndScale(bundle = null) {
    const activeBundle = bundle || this.cachedBundles?.get?.(this.complexKey) || null;
    const sm = activeBundle?.stageMetrics || activeBundle?.cfg?.stageMetrics || null;
    const c = Array.isArray(sm?.center) && sm.center.length >= 3 ? sm.center : [0, 0, 0];
    const radius = Number.isFinite(Number(sm?.radius)) ? Math.max(14.0, Number(sm.radius)) : 22.0;
    const rigScale = Number.isFinite(Number(sm?.rigScale)) ? Math.max(0.85, Number(sm.rigScale)) : 1.0;
    const shadowHalf = Number.isFinite(Number(sm?.shadowHalf)) ? Math.max(24, Number(sm.shadowHalf)) : 28;
    const shadowFar = Number.isFinite(Number(sm?.shadowFar)) ? Math.max(140, Number(sm.shadowFar)) : 154;
    return {
      anchor: new THREE.Vector3(Number(c[0]) || 0, Number(c[1]) || 0, Number(c[2]) || 0),
      radius,
      rigScale,
      shadowHalf,
      shadowFar,
    };
  }

  _applyProteinStageBounds(bundle = null) {
    const { radius } = this._getProteinRigAnchorAndScale(bundle);
    const farDist = Math.max(600.0, Math.ceil(radius * 20.0));
    if (this.controls) {
      this.controls.minDistance = Math.max(2.0, Math.round(radius * 0.10 * 10) / 10);
      this.controls.maxDistance = Math.max(400.0, Math.ceil(radius * 14.0));
    }
    if (this._perspCamera && this._perspCamera.far !== farDist) {
      this._perspCamera.far = farDist;
      this._perspCamera.updateProjectionMatrix?.();
    }
    if (this._orthoCamera && this._orthoCamera.far !== farDist) {
      this._orthoCamera.far = farDist;
      this._orthoCamera.updateProjectionMatrix?.();
    }
  }

  _updateLightTransformsForBasis(basis, bundle = null) {
    const matSet = this.activeMatSet;
    if (!matSet || !basis || !this.activeLights?.length) return;
    const { anchor, rigScale, shadowHalf, shadowFar } = this._getProteinRigAnchorAndScale(bundle);
    if (this.renderBackend === 'webgl2') {
      // Hemisphere light sits at index 0, directional lights follow.
      let dirIdx = 0;
      for (const l of this.activeLights) {
        if (!l?.isDirectionalLight) continue;
        const lc = matSet.lights?.[dirIdx];
        const curIdx = dirIdx;
        dirIdx += 1;
        if (!lc) continue;
        const [sr, su, sf] = lc.studioPos;
        l.position
          .copy(anchor)
          .addScaledVector(basis.right, sr * rigScale)
          .addScaledVector(basis.up, su * rigScale)
          .addScaledVector(basis.forward, sf * rigScale);
        if (l.target) {
          l.target.position.copy(anchor);
          l.target.updateMatrixWorld(true);
        }
        if (curIdx === 0 && l.shadow?.camera) {
          l.shadow.camera.left = -shadowHalf;
          l.shadow.camera.right = shadowHalf;
          l.shadow.camera.top = shadowHalf;
          l.shadow.camera.bottom = -shadowHalf;
          l.shadow.camera.far = shadowFar;
          l.shadow.camera.updateProjectionMatrix?.();
        }
        l.updateMatrixWorld(true);
      }
      return;
    }

    for (let i = 0; i < Math.min(this.activeLights.length, matSet.lights?.length || 0); i += 1) {
      const lc = matSet.lights[i];
      const light = this.activeLights[i];
      const [sr, su, sf] = lc.studioPos;
      light.width = lc.w * rigScale;
      light.height = lc.h * rigScale;
      light.position
        .copy(anchor)
        .addScaledVector(basis.right, sr * rigScale)
        .addScaledVector(basis.up, su * rigScale)
        .addScaledVector(basis.forward, sf * rigScale);
      light.lookAt(anchor);
      light.updateMatrixWorld(true);
    }
  }

  _renderWebgpuDragRaster() {
    if (!this.renderer || !this.scene || !this.camera || !this._webgpuRasterSupported) return;
    try {
      this.renderer.render(this.scene, this.camera);
    } catch (err) {
      this._webgpuRasterSupported = false;
      console.warn('[StudioEngine] WebGPU raster drag preview unavailable; falling back to dynamicLowRes:', err);
      if (this._pendingCameraSettle) {
        this._pendingCameraSettle = false;
        this._settleWebgpuCamera();
      }
    }
  }

  _settleWebgpuCamera() {
    if (
      this.renderBackend !== 'webgpu' ||
      this.triangles === 0 ||
      !this.pathTracer?.scene ||
      !this.pathTracer._cameraRayFnHandle
    ) {
      return;
    }
    this._ptRenderEpoch = this._cameraEpoch;
    this.pathTracer.updateCamera();
    if (!this.lightsPinnedToWorld) {
      if (this.activeMatSet && this.activeBasis) {
        const fwd = this.activeBasis.forward;
        const up = this.activeBasis.up;
        const prevF = this._lastEnvBasisForward;
        const prevU = this._lastEnvBasisUp;
        const dotF = prevF ? fwd.x * prevF[0] + fwd.y * prevF[1] + fwd.z * prevF[2] : -1;
        const dotU = prevU ? up.x * prevU[0] + up.y * prevU[1] + up.z * prevU[2] : -1;
        if (!prevF || dotF < 0.9998 || dotU < 0.9998) {
          const prevEnv = this.activeEnvTex;
          this.activeEnvTex = createStudioHDRI(this.activeMatSet.hdri, this.activeBasis);
          this.scene.environment = this.activeEnvTex;
          this._lastEnvBasisForward = [fwd.x, fwd.y, fwd.z];
          this._lastEnvBasisUp = [up.x, up.y, up.z];
          this.pathTracer.updateEnvironment?.();
          if (prevEnv) prevEnv.dispose();
        }
      }
      this.pathTracer.updateLights?.();
    }
    this.complete = false;
    this.oidnComplete = false;
    this.renderCompletedMs = null;
    this.renderStartMs = performance.now();
    this._renderStudioFogOverlay();
    this._scheduleViewSliceRebuildOnSettle();
    this._emitUpdate();
  }

  _flushInteractionSettle() {
    if (!this._pendingCameraSettle) return;
    this._pendingCameraSettle = false;
    this._settleWebgpuCamera();
  }

  _stepLevelAnimation() {
    const anim = this._levelAnim;
    if (!anim || !this.camera || !this.controls) return;
    const elapsed = performance.now() - anim.startMs;
    const rawT = anim.durationMs > 0 ? Math.min(1, elapsed / anim.durationMs) : 1;
    const t = rawT < 1 ? 1 - Math.pow(1 - rawT, 3) : 1;

    const up = new THREE.Vector3().lerpVectors(anim.fromUp, anim.toUp, t);
    const forward = new THREE.Vector3()
      .subVectors(this.camera.position, this.controls.target)
      .normalize();
    up.addScaledVector(forward, -up.dot(forward));
    if (up.lengthSq() < 1e-6) {
      up.copy(anim.toUp);
    } else {
      up.normalize();
    }

    this._suppressControlsChange = true;
    try {
      this.camera.up.copy(up);
      this.camera.lookAt(this.controls.target);
      this.camera.updateMatrixWorld(true);
    } finally {
      this._suppressControlsChange = false;
    }
    this._syncCameraFocusDistance();
    const snap = this.getCameraSnapshot();
    if (snap) {
      this.activeBasis = computeBasisFromSnapshot(snap);
      if (this.activeMatSet && !this.lightsPinnedToWorld) {
        this._updateLightTransformsForBasis(this.activeBasis);
      }
    }
    this._renderStudioOverlayLabels();
    if (this.renderBackend === 'webgl2') {
      this._requestWebGLRender();
    } else if (this._webgpuRasterSupported && t < 1) {
      this._renderWebgpuDragRaster();
    }

    if (t >= 1) {
      this._levelAnim = null;
      this._cameraEpoch += 1;
      if (this.renderBackend === 'webgpu') {
        this._settleWebgpuCamera();
      } else {
        this._renderWebGLNow();
      }
    }
  }

  /**
   * Smoothly aligns camera `up` to world +Y (or +Z when viewing top-down) while preserving
   * exact look direction, target, and distance. Never called automatically on sync.
   */
  levelCamera({ durationMs = 250 } = {}) {
    const snap = this.getCameraSnapshot();
    if (!snap || !this.camera || !this.controls) return null;
    const targetUpArr = levelUpVector(snap.position, snap.target, snap.up);
    const fromUp = new THREE.Vector3(...snap.up).normalize();
    const toUp = new THREE.Vector3(...targetUpArr).normalize();

    if (durationMs <= 0 || fromUp.distanceToSquared(toUp) < 1e-6) {
      this._levelAnim = null;
      const basis = computeBasisFromSnapshot({ ...snap, up: targetUpArr });
      this._applyCameraToControls(basis, { fovDeg: snap.fovDeg, focusToOrigin: false });
      if (this.activeMatSet && !this.lightsPinnedToWorld) {
        this._applyLightingForBasis(basis, {
          syncPathTracer: this.renderBackend === 'webgpu' && this.triangles > 0,
        });
      }
      this._cameraEpoch += 1;
      if (this.renderBackend === 'webgl2') {
        this._renderWebGLNow();
      } else if (this.triangles > 0 && this.pathTracer?.scene) {
        this._settleWebgpuCamera();
      }
      this._renderStudioOverlayLabels();
      return this.getCameraSnapshot();
    }

    this._levelAnim = {
      fromUp,
      toUp,
      startMs: performance.now(),
      durationMs,
    };
    return snap;
  }

  setLightsPinnedToWorld(pinned) {
    this.lightsPinnedToWorld = Boolean(pinned);
  }

  setTrackOrbitCenterFocus(track) {
    this.trackOrbitCenterFocus = Boolean(track);
    if (this.trackOrbitCenterFocus) {
      this.focusWorldPoint = null;
    }
    this._syncCameraFocusDistance();
    if (this.renderBackend === 'webgpu' && this.triangles > 0 && this.pathTracer?.scene) {
      this._cameraEpoch += 1;
      this._settleWebgpuCamera();
    }
  }

  setFocusWorldPoint(point3) {
    if (Array.isArray(point3) && point3.length >= 3 && point3.every((v) => Number.isFinite(Number(v)))) {
      this.focusWorldPoint = [Number(point3[0]), Number(point3[1]), Number(point3[2])];
      this.trackOrbitCenterFocus = false;
    } else {
      this.focusWorldPoint = null;
      this.trackOrbitCenterFocus = true;
    }
    this._syncCameraFocusDistance();
    if (this.renderBackend === 'webgpu' && this.triangles > 0 && this.pathTracer?.scene) {
      this._cameraEpoch += 1;
      this._settleWebgpuCamera();
    }
  }

  async _initWebGL2Fallback({ canvas, w, h, fallbackReason, webglRendererFactory = null }) {
    const threeClassic = await import('three');
    const renderer =
      typeof webglRendererFactory === 'function'
        ? await webglRendererFactory({ canvas, width: w, height: h })
        : new threeClassic.WebGLRenderer({
            canvas,
            antialias: true,
            alpha: false,
            preserveDrawingBuffer: true,
            powerPreference: 'high-performance',
          });

    let glRenderer = '';
    let glVendor = '';
    let maxTex2d = 0;
    try {
      const gl = renderer.getContext?.();
      if (gl) {
        const dbg = gl.getExtension?.('WEBGL_debug_renderer_info');
        glRenderer =
          (dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : null) ||
          gl.getParameter(gl.RENDERER) ||
          '';
        glVendor =
          (dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : null) ||
          gl.getParameter(gl.VENDOR) ||
          '';
        maxTex2d = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 0;
      }
    } catch {
      // ignore context inspection failures in stripped environments
    }

    const isSoftwareGl = /llvmpipe|swiftshader|softpipe|basic render/i.test(String(glRenderer));
    const pixelRatio = this._fixedSize || isSoftwareGl ? 1 : Math.min(globalThis.devicePixelRatio || 1, 2);

    if (renderer.shadowMap) {
      renderer.shadowMap.enabled = !isSoftwareGl;
      if (renderer.shadowMap.enabled) {
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      }
    }
    renderer.setPixelRatio?.(pixelRatio);
    renderer.setSize?.(w, h, false);
    if ('localClippingEnabled' in renderer) {
      renderer.localClippingEnabled = true;
    }
    if ('outputColorSpace' in renderer) {
      renderer.outputColorSpace = THREE.SRGBColorSpace;
    }

    this._pmremGenerator = null;
    if (typeof renderer.getContext === 'function' && renderer.getContext()) {
      try {
        const pmrem = new threeClassic.PMREMGenerator(renderer);
        pmrem.compileEquirectangularShader?.();
        this._pmremGenerator = pmrem;
      } catch {
        this._pmremGenerator = null;
      }
    }

    if (typeof canvas?.addEventListener === 'function') {
      this._onContextLost = (ev) => {
        ev?.preventDefault?.();
        this.deviceLostCount += 1;
        this.lastDeviceLostReason = 'WebGL2 context lost';
        this._emitUpdate();
      };
      this._onContextRestored = () => {
        this._requestWebGLRender();
      };
      canvas.addEventListener('webglcontextlost', this._onContextLost);
      canvas.addEventListener('webglcontextrestored', this._onContextRestored);
    }

    this.renderer = renderer;
    this.renderBackend = 'webgl2';
    this.fallbackReason = fallbackReason || 'WebGPU unavailable';
    this.pathTracer = null;
    this.denoiser = null;
    this.useOidn = false;
    this.oidnComplete = false;
    this.oidnError = null;
    this.gpuDiagnostics = {
      backend: 'webgl2',
      fallbackReason: this.fallbackReason,
      adapterName: `${glRenderer || 'WebGL2'} (WebGL2 Fallback)`,
      vendor: glVendor || 'WebGL2',
      architecture: isSoftwareGl ? 'WebGL2 Software PBR' : 'WebGL2 Raster PBR',
      device: glRenderer || 'webgl2',
      description: this.fallbackReason,
      hasShaderF16: false,
      hasSubgroups: false,
      hasTimestampQuery: false,
      features: ['webgl2-pbr'],
      limits: {
        maxStorageBufferBindingSize: 0,
        maxComputeWorkgroupStorageSize: 0,
        maxTextureDimension2D: maxTex2d || 0,
        maxBufferSize: 0,
      },
      crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
    };

    console.warn('[StudioEngine] Falling back to WebGL2 PBR renderer:', this.fallbackReason);
  }

  _requestWebGLRender() {
    this._webglNeedsRender = true;
  }

  _renderWebGLNow() {
    if (this._disposed || this.renderBackend !== 'webgl2' || !this.renderer || !this.scene || !this.camera) {
      return;
    }
    this._webglNeedsRender = false;
    this.renderer.render(this.scene, this.camera);
    this._renderStudioFogOverlay();
  }

  _enqueueSceneOp(opFn) {
    const run = async () => {
      if (this._disposed) return undefined;
      await this._waitForCompilerIdle();
      if (this._disposed) return undefined;
      this._sceneBusy = true;
      try {
        return await opFn();
      } finally {
        this._sceneBusy = false;
      }
    };
    const next = this._sceneChain.then(run, run);
    this._sceneChain = next.catch(() => {});
    return next;
  }

  async _waitForCompilerIdle(maxWaitMs = 2500) {
    const backend = this.pathTracer?._pathTracer;
    if (!backend || !backend.compiling) return;
    const deadline = performance.now() + maxWaitMs;
    while (backend.compiling && performance.now() < deadline && !this._disposed) {
      const prevTick = this._renderTickCount;
      await new Promise((r) => setTimeout(r, 24));
      if (
        backend.compiling &&
        this._renderTickCount === prevTick &&
        this.pathTracer &&
        this.pathTracer.scene &&
        !this._sceneBusy &&
        !this._disposed
      ) {
        try {
          this.pathTracer.renderSample();
        } catch {
          // ignore transient errors while compiler drains
        }
      }
    }
  }

  _emitUpdate() {
    this._onUpdate?.(this.getState());
  }

  _buildBundleFromInput(complexKey, complexInput, opts = {}) {
    const t0 = performance.now();
    const knownCfg = COMPLEX_CONFIGS[complexKey];
    const ligandRes = complexInput?.ligandRes ?? knownCfg?.ligandRes;
    let parsed;
    if (typeof complexInput === 'string') {
      parsed = parsePDB(complexInput, ligandRes);
    } else if (complexInput?.parsedComplex) {
      parsed = fromParsedComplex(complexInput.parsedComplex, opts.metalAtoms || complexInput.metalAtoms || null);
      if ((!parsed.metalAtoms || parsed.metalAtoms.length === 0) && typeof complexInput.pdbText === 'string') {
        const tmp = parsePDB(complexInput.pdbText, ligandRes);
        parsed.metalAtoms = tmp.metalAtoms || [];
      }
    } else if (complexInput?.pdbText) {
      parsed = parsePDB(complexInput.pdbText, ligandRes);
    } else {
      throw new Error(`Unsupported complex payload for ${complexKey}`);
    }

    const cfg = knownCfg || buildDynamicComplexConfig(complexKey, parsed);
    const stageMetrics = cfg.stageMetrics || computeProteinStageMetrics(parsed);
    const roInit = normalizeResidueOverrides(this.sceneAppearance?.residueOverrides);
    const pocketRadius = Number(opts.pocketRadius ?? this.sceneAppearance.pocketRadius ?? cfg.pocketRadius ?? 5.0);

    const initialLigStyle = this.sceneAppearance?.ligandStyle || 'ball-and-stick';
    const ligandByElem = buildLigandGeometryByElement(parsed.ligandAtoms, {
      style: initialLigStyle,
      isCrystalRef: false,
    });
    const metalsByElem = parsed.metalAtoms?.length
      ? buildBallAndStickByElement(parsed.metalAtoms, {
          atomScale: 0.55,
          bondRadius: 0.12,
          sameResidueOnly: true,
        })
      : new Map();

    const sig = `${parsed.proteinAtoms.length}:${parsed.ligandAtoms.length}:${parsed.metalAtoms?.length || 0}`;
    const bundle = {
      complexKey,
      cfg,
      stageMetrics,
      parsed,
      fogCoords: new Float32Array(0),
      sig,
      surfaceCache: new Map(),
      ligandSurfaceCache: new Map(),
      activeLigandSurfaceGeo: null,
      ribbonsByChain: new Map(),
      ribbonOverrides: [],
      ribbonA: null,
      ribbonB: null,
      pocketRadius,
      builtOverridesSig: '',
      activePocketKeySig: '',
      pocketByElem: new Map(),
      ligandByElem,
      builtLigandStyle: initialLigStyle,
      activePoseAtoms: null,
      activeLigandByElem: null,
      crystalRefByElem: null,
      builtCrystalRefStyle: null,
      hasCrystalReference: false,
      showCrystalReference: false,
      metalsByElem,
      hbondGeometry: null,
      hbondCount: 0,
      pocketResidueCount: 0,
      buildMs: 0,
    };
    this._syncBundleResidueOverrides(bundle, {
      ...this.sceneAppearance,
      pocketRadius,
      residueOverrides: roInit,
    });
    bundle.buildMs = Math.round(performance.now() - t0);
    this.cachedBundles.set(complexKey, bundle);
    return bundle;
  }

  _computePosePocketSig(atoms) {
    if (!Array.isArray(atoms) || atoms.length === 0) return 'crystal';
    const n = atoms.length;
    const idxs = n === 1 ? [0] : n === 2 ? [0, 1] : [0, Math.floor(n / 2), n - 1];
    const parts = [String(n)];
    for (const i of idxs) {
      const a = atoms[i];
      if (!a) continue;
      parts.push(
        `${Math.round((Number(a.x) || 0) * 20)},${Math.round((Number(a.y) || 0) * 20)},${Math.round((Number(a.z) || 0) * 20)}`
      );
    }
    return parts.join(':');
  }

  _computePocketAtomKeySig(pocketAtoms) {
    if (!Array.isArray(pocketAtoms) || pocketAtoms.length === 0) return '';
    const keys = new Set();
    for (const a of pocketAtoms) {
      const rk = normalizeResidueKey(`${a.chain}:${a.resSeq}`);
      if (rk) keys.add(rk);
    }
    return Array.from(keys).sort().join(',');
  }

  _syncBundleResidueOverrides(bundle, appearance = this.sceneAppearance) {
    if (!bundle?.parsed) return;
    const ro = normalizeResidueOverrides(appearance?.residueOverrides);
    const pocketRadius = Number(appearance?.pocketRadius ?? bundle.pocketRadius ?? 5.0);
    const cartoonQuality = appearance?.cartoonQuality || 'high';
    const cartoonSmoothness = Number.isFinite(Number(appearance?.cartoonSmoothness))
      ? Math.max(0, Math.min(10, Math.round(Number(appearance.cartoonSmoothness))))
      : 5;
    const posePocketSig = this._computePosePocketSig(bundle.activePoseAtoms);
    const nextSig = JSON.stringify({ ro, pocketRadius, posePocketSig, cartoonQuality, cartoonSmoothness });
    if (bundle.builtOverridesSig === nextSig) return;

    disposeGeometryMap(bundle.ribbonsByChain);
    if (Array.isArray(bundle.ribbonOverrides)) {
      for (const item of bundle.ribbonOverrides) {
        if (item.geo?.boundsTree) item.geo.boundsTree = null;
        item.geo?.dispose?.();
      }
    }
    disposeGeometryMap(bundle.pocketByElem);
    if (bundle.hbondGeometry && !bundle.hbondFromPose) {
      if (bundle.hbondGeometry.boundsTree) bundle.hbondGeometry.boundsTree = null;
      bundle.hbondGeometry.dispose();
    }

    const hiddenSet = new Set(ro.hidden);
    const ribbonsByChain = new Map();
    const ribbonOverrides = [];
    for (const [chId, caList] of bundle.parsed.chains.entries()) {
      const { baseGeo, overrideGeos } = buildChainRibbonsWithOverrides(chId, caList, ro, {
        quality: cartoonQuality,
        smoothness: cartoonSmoothness,
      });
      if (baseGeo) ribbonsByChain.set(chId, baseGeo);
      for (const [hex, geo] of overrideGeos.entries()) {
        ribbonOverrides.push({ chainId: chId, hex, geo });
      }
    }
    const chainKeys = [...ribbonsByChain.keys()];
    bundle.ribbonsByChain = ribbonsByChain;
    bundle.ribbonOverrides = ribbonOverrides;
    bundle.ribbonA = chainKeys[0] ? ribbonsByChain.get(chainKeys[0]) : null;
    bundle.ribbonB = chainKeys[1] ? ribbonsByChain.get(chainKeys[1]) : null;

    const visibleProtAtoms = hiddenSet.size > 0
      ? bundle.parsed.proteinAtoms.filter((a) => {
          const rk = normalizeResidueKey(`${a.chain}:${a.resSeq}`);
          return !rk || !hiddenSet.has(rk);
        })
      : bundle.parsed.proteinAtoms;

    let pocketResidueKeys = null;
    if (ro.sticks.length > 0 || ro.hiddenSticks.length > 0 || hiddenSet.size > 0) {
      const activeLigAtoms = bundle.activePoseAtoms || bundle.parsed.ligandAtoms;
      const baseAuto = extractPocketAndHBonds(visibleProtAtoms, activeLigAtoms, pocketRadius, {
        includePocketAtoms: true,
        maxPocketResidues: Infinity,
        hbondCutoff: 3.5,
        maxHbonds: 16,
      });
      const keys = new Set();
      for (const a of baseAuto.pocketAtoms) {
        const rk = normalizeResidueKey(`${a.chain}:${a.resSeq}`);
        if (rk) keys.add(rk);
      }
      for (const k of ro.hiddenSticks) keys.delete(k);
      for (const k of ro.sticks) {
        if (!hiddenSet.has(k)) keys.add(k);
      }
      pocketResidueKeys = keys;
    }

    const activeLigForHbonds = bundle.activePoseAtoms || bundle.parsed.ligandAtoms;
    const { pocketAtoms, hbondGeometry, hbondCount, pocketResidueCount } = extractPocketAndHBonds(
      visibleProtAtoms,
      activeLigForHbonds,
      pocketRadius,
      {
        includePocketAtoms: true,
        maxPocketResidues: Infinity,
        pocketResidueKeys,
        hbondCutoff: 3.5,
        maxHbonds: 16,
      }
    );

    bundle.pocketByElem = buildBallAndStickByElement(pocketAtoms, {
      atomScale: 0.175,
      bondRadius: 0.105,
      sameResidueOnly: true,
      colorOverrideMap: ro.colors,
    });
    if (!bundle.hbondFromPose) {
      bundle.hbondGeometry = hbondGeometry;
      bundle.hbondCount = hbondCount;
    } else if (hbondGeometry) {
      hbondGeometry.dispose();
    }
    bundle.pocketRadius = pocketRadius;
    bundle.pocketResidueCount = pocketResidueCount;
    bundle.activePocketKeySig = this._computePocketAtomKeySig(pocketAtoms);
    bundle.fogCoords = new Float32Array(0);
    bundle.builtOverridesSig = nextSig;
  }

  setSurfaceProvider(providerFn) {
    this._surfaceProvider = typeof providerFn === 'function' ? providerFn : null;
  }

  _disposeBundle(bundle) {
    if (!bundle) return;
    if (bundle.surfaceCache) {
      for (const entry of bundle.surfaceCache.values()) {
        if (entry?.geometry) {
          if (entry.geometry.boundsTree) entry.geometry.boundsTree = null;
          entry.geometry.dispose();
        }
      }
      bundle.surfaceCache.clear();
    }
    if (bundle.ligandSurfaceCache) {
      for (const geo of bundle.ligandSurfaceCache.values()) {
        if (geo) {
          if (geo.boundsTree) geo.boundsTree = null;
          geo.dispose();
        }
      }
      bundle.ligandSurfaceCache.clear();
    }
    bundle.activeLigandSurfaceGeo = null;
    bundle.activePoseAtoms = null;
    if (bundle.ribbonsByChain) {
      for (const geo of bundle.ribbonsByChain.values()) geo.dispose();
      bundle.ribbonsByChain.clear();
    }
    if (Array.isArray(bundle.ribbonOverrides)) {
      for (const item of bundle.ribbonOverrides) {
        if (item.geo?.boundsTree) item.geo.boundsTree = null;
        item.geo?.dispose?.();
      }
      bundle.ribbonOverrides = [];
    }
    if (bundle.hbondGeometry) {
      bundle.hbondGeometry.dispose();
      bundle.hbondGeometry = null;
    }
    disposeGeometryMap(bundle.ligandByElem);
    disposeGeometryMap(bundle.activeLigandByElem);
    disposeGeometryMap(bundle.crystalRefByElem);
    disposeGeometryMap(bundle.pocketByElem);
    disposeGeometryMap(bundle.metalsByElem);
  }

  _putBundleSurfaceCache(bundle, cacheKey, entry) {
    if (!bundle?.surfaceCache) return;
    if (bundle.surfaceCache.has(cacheKey)) {
      const prev = bundle.surfaceCache.get(cacheKey);
      bundle.surfaceCache.delete(cacheKey);
      if (prev?.geometry && prev.geometry !== entry?.geometry) {
        if (prev.geometry.boundsTree) prev.geometry.boundsTree = null;
        prev.geometry.dispose?.();
      }
    }
    const activeGeos = new Set();
    if (this.activeSceneGroup) {
      this.activeSceneGroup.traverse((o) => {
        if (o.isMesh && o.geometry) activeGeos.add(o.geometry);
      });
    }
    while (bundle.surfaceCache.size >= MAX_CACHED_SURFACES) {
      let evictedKey = null;
      let evictedEntry = null;
      for (const [k, v] of bundle.surfaceCache.entries()) {
        if (!activeGeos.has(v?.geometry)) {
          evictedKey = k;
          evictedEntry = v;
          break;
        }
      }
      if (evictedKey === null) break;
      bundle.surfaceCache.delete(evictedKey);
      if (evictedEntry?.geometry) {
        if (evictedEntry.geometry.boundsTree) evictedEntry.geometry.boundsTree = null;
        evictedEntry.geometry.dispose?.();
      }
    }
    bundle.surfaceCache.set(cacheKey, entry);
  }

  _getActiveSliceCenter() {
    const bundle = this.cachedBundles.get(this.complexKey);
    const atoms = bundle?.activePoseAtoms?.length ? bundle.activePoseAtoms : null;
    if (!atoms || atoms.length === 0) return [0, 0, 0];
    let sx = 0;
    let sy = 0;
    let sz = 0;
    for (const a of atoms) {
      sx += Number(a.x) || 0;
      sy += Number(a.y) || 0;
      sz += Number(a.z) || 0;
    }
    const n = atoms.length;
    return [sx / n, sy / n, sz / n];
  }

  _resolveActiveSliceSpec(appearance = this.sceneAppearance) {
    const vo = normalizeViewOptics(appearance?.viewOptics);
    if (!vo.sliceMode || vo.sliceMode === 'none') return null;
    const snap = this.getCameraSnapshot() || { position: [0, 0, 42], target: [0, 0, 0] };
    const fx = (snap.target?.[0] || 0) - (snap.position?.[0] || 0);
    const fy = (snap.target?.[1] || 0) - (snap.position?.[1] || 0);
    const fz = (snap.target?.[2] || 0) - (snap.position?.[2] || 0);
    const fLen = Math.hypot(fx, fy, fz) || 1;
    let normal = [-fx / fLen, -fy / fLen, -fz / fLen];
    if (vo.sliceMode === 'plane-x') normal = [1, 0, 0];
    else if (vo.sliceMode === 'plane-y') normal = [0, 1, 0];
    else if (vo.sliceMode === 'plane-z') normal = [0, 0, 1];
    const center = this._getActiveSliceCenter();
    const rustMode = vo.sliceMode === 'view-slab'
      ? 'slab'
      : vo.sliceMode === 'pocket-sphere'
        ? 'sphere'
        : 'plane';
    const nxQ = Math.round(normal[0] * 100);
    const nyQ = Math.round(normal[1] * 100);
    const nzQ = Math.round(normal[2] * 100);
    const cxQ = Math.round(center[0] * 10);
    const cyQ = Math.round(center[1] * 10);
    const czQ = Math.round(center[2] * 10);
    const cacheTag = `${vo.sliceMode}:${vo.sliceOffset.toFixed(1)}:${vo.sliceThickness.toFixed(1)}:${vo.sliceInvert ? 1 : 0}:${nxQ},${nyQ},${nzQ}@${cxQ},${cyQ},${czQ}`;
    return {
      rawMode: vo.sliceMode,
      rustMode,
      normal,
      center,
      offset: vo.sliceOffset,
      thickness: vo.sliceThickness,
      invert: Boolean(vo.sliceInvert),
      cacheTag,
    };
  }

  _maybeClipMeshGeometry(geo, { isSurface = false, appearance = this.sceneAppearance } = {}) {
    if (!geo) return geo;
    const vo = normalizeViewOptics(appearance?.viewOptics);
    const isWebGpu = this.renderBackend === 'webgpu';
    const includeSlab = Boolean(isWebGpu && vo.slabEnabled);
    const includeSlice = Boolean(!isSurface && vo.sliceMode !== 'none' && vo.sliceAffectAtoms);
    const clipSpec = buildStudioClipPlanes(vo, this.getCameraSnapshot(), {
      includeSlab,
      includeSlice,
      sliceCenter: this._getActiveSliceCenter(),
    });
    const needsMeshClip = includeSlab || includeSlice || Boolean(!isWebGpu && vo.slabEnabled && (clipSpec.invertedSlab || clipSpec.sphere));
    if (!needsMeshClip || !clipSpec.isActive) return geo;
    const clipped = clipBufferGeometryToSlab(geo, clipSpec);
    this._clippedMeshClones.push(clipped);
    return clipped;
  }

  async _ensureBundleSurface(bundle, appearance) {
    if (!bundle || !bundle.parsed.proteinAtoms.length) return null;
    const mode = ['ses', 'sas', 'vdw'].includes(appearance?.surfaceMode)
      ? appearance.surfaceMode
      : 'ses';
    const qual = resolveSurfaceQualitySpec(appearance?.surfaceQuality);
    const smoothPasses = Number.isFinite(Number(appearance?.surfaceSmoothness))
      ? Math.max(0, Math.min(10, Math.round(Number(appearance.surfaceSmoothness))))
      : qual.smoothPasses;
    const rawProbe = Number(appearance?.surfaceProbeRadius ?? 1.4);
    const probeRadius = mode === 'vdw' ? 0.0 : Math.min(2.0, Math.max(0.8, Number.isFinite(rawProbe) ? rawProbe : 1.4));
    const sliceSpec = this._resolveActiveSliceSpec(appearance);
    const useCarve = Boolean(
      !sliceSpec &&
      appearance?.surfaceCarve === 'preset' &&
        bundle.cfg &&
        (bundle.cfg.surfaceChainFilter?.length ||
          bundle.cfg.carveMode === 'sphere' ||
          bundle.cfg.carveMode === 'halfplane' ||
          bundle.cfg.carveMode === 'pocket_window')
    );
    const carveMode = sliceSpec ? 'none' : (useCarve ? 'preset' : 'none');
    const useSasaUv = appearance?.components?.surface?.colorMode === 'sasa';
    const aoStrength = useSasaUv
      ? 0
      : Math.round(Math.min(1, Math.max(0, Number(appearance?.ambientOcclusion ?? 0.72))) * 100) / 100;
    const ro = normalizeResidueOverrides(appearance?.residueOverrides);
    const hiddenSet = new Set(ro.hidden);
    const poseKey = this.poseInfo
      ? `${this.poseInfo.runId}:${this._activeLigandId || 'native'}:${this.poseInfo.poseId}`
      : 'crystal';
    const sliceKeyPart = sliceSpec ? `|sl:${sliceSpec.cacheTag}` : '';
    const exclKeyPart = ro.hidden.length > 0 ? `|ex:${ro.hidden.join(',')}` : '';
    const aoKeyPart = aoStrength > 0.005 ? `|ao:${aoStrength.toFixed(2)}` : '|ao:0';
    const cacheKey = `${mode}|${qual.id}|s${smoothPasses}|${probeRadius.toFixed(2)}|${carveMode}|${useSasaUv ? 'sasa' : 'planar'}|${poseKey}${sliceKeyPart}${exclKeyPart}${aoKeyPart}`;

    const cached = bundle.surfaceCache.get(cacheKey);
    if (cached) {
      bundle.surfaceCache.delete(cacheKey);
      bundle.surfaceCache.set(cacheKey, cached);
      this.surfaceMetrics = cached.metrics || null;
      return cached.geometry;
    }

    if (this._surfaceProvider) {
      try {
        const chunk = await this._surfaceProvider({
          complex_id: bundle.complexKey,
          mode,
          probe_radius: probeRadius,
          resolution: qual.resolution,
          chains: useCarve && bundle.cfg?.surfaceChainFilter?.length ? bundle.cfg.surfaceChainFilter : null,
          carve_mode: carveMode,
          centered_ligand_coords: this._activeCenteredLigandCoords || null,
          ligand_id: this._activeLigandId || null,
          smooth_passes: smoothPasses,
          slice_mode: sliceSpec?.rustMode || null,
          slice_normal: sliceSpec?.normal || null,
          slice_center: sliceSpec?.center || null,
          slice_offset: sliceSpec?.offset || 0,
          slice_thickness: sliceSpec?.thickness || 14,
          slice_invert: Boolean(sliceSpec?.invert),
          exclude_residues: ro.hidden,
        });
        if (chunk && chunk.positions && chunk.indices) {
          const geometry = meshChunkToBufferGeometry(chunk, { useSasaUv, aoStrength });
          const metrics = chunk.metrics || null;
          this._putBundleSurfaceCache(bundle, cacheKey, { geometry, metrics });
          this.surfaceMetrics = metrics;
          return geometry;
        }
      } catch (err) {
        console.warn('[StudioEngine] Rust surface provider fell back to local EDT:', err);
      }
    }

    let surfaceAtoms =
      useCarve && bundle.cfg?.surfaceChainFilter?.length
        ? bundle.parsed.proteinAtoms.filter((a) => bundle.cfg.surfaceChainFilter.includes(a.chain))
        : bundle.parsed.proteinAtoms;
    if (hiddenSet.size > 0) {
      surfaceAtoms = surfaceAtoms.filter((a) => {
        const rk = normalizeResidueKey(`${a.chain}:${a.resSeq}`);
        return !rk || !hiddenSet.has(rk);
      });
    }
    if (useCarve && bundle.cfg?.carveMode === 'pocket_window' && bundle.parsed.ligandAtoms?.length) {
      const ligAtoms = bundle.parsed.ligandAtoms;
      let lx = 0;
      let ly = 0;
      let lz = 0;
      for (const a of ligAtoms) {
        lx += a.x;
        ly += a.y;
        lz += a.z;
      }
      lx /= ligAtoms.length;
      ly /= ligAtoms.length;
      lz /= ligAtoms.length;
      const camDir = new THREE.Vector3(...(bundle.cfg.cameraDir || [0.82, -0.25, 0.52])).normalize();
      const pocketR2 = Math.pow(bundle.cfg.pocketRadius ?? 4.6, 2);
      const frontOffset = bundle.cfg.windowFrontOffset ?? 2.0;
      const winPerp2 = Math.pow(bundle.cfg.windowRadius ?? 7.2, 2);
      const excluded = new Set();
      for (const a of surfaceAtoms) {
        const resKey = `${String(a.chain || '').toUpperCase()}:${a.resSeq}:${a.insCode || ''}`;
        if (excluded.has(resKey)) continue;
        let inPocket = false;
        for (const la of ligAtoms) {
          const dx = a.x - la.x;
          const dy = a.y - la.y;
          const dz = a.z - la.z;
          if (dx * dx + dy * dy + dz * dz <= pocketR2) {
            inPocket = true;
            break;
          }
        }
        let inFrontWindow = false;
        if (!inPocket) {
          const dx = a.x - lx;
          const dy = a.y - ly;
          const dz = a.z - lz;
          const dot = dx * camDir.x + dy * camDir.y + dz * camDir.z;
          if (dot > frontOffset) {
            const perp2 = Math.max(0, dx * dx + dy * dy + dz * dz - dot * dot);
            if (perp2 < winPerp2) {
              inFrontWindow = true;
            }
          }
        }
        if (inPocket || inFrontWindow) {
          excluded.add(resKey);
        }
      }
      if (excluded.size > 0) {
        const rearSealOffset = bundle.cfg.rearSealOffset ?? -5.4;
        surfaceAtoms = surfaceAtoms.filter((a) => {
          const dot = (a.x - lx) * camDir.x + (a.y - ly) * camDir.y + (a.z - lz) * camDir.z;
          if (dot < rearSealOffset) return true;
          return !excluded.has(`${String(a.chain || '').toUpperCase()}:${a.resSeq}:${a.insCode || ''}`);
        });
      }
    }
    if (surfaceAtoms.length === 0) return null;

    const surfOpts = {
      mode,
      probeRadius,
      resolution: qual.resolution,
      smoothPasses,
      useSasaUv,
      aoStrength,
      slice: sliceSpec
        ? {
            mode: sliceSpec.rawMode,
            normal: sliceSpec.normal,
            center: sliceSpec.center,
            offset: sliceSpec.offset,
            thickness: sliceSpec.thickness,
            invert: sliceSpec.invert,
          }
        : null,
    };
    if (useCarve && bundle.cfg.carveMode === 'sphere') {
      const dir = new THREE.Vector3(...bundle.cfg.cameraDir).normalize();
      const cc = dir.multiplyScalar(bundle.cfg.carveCenterOffset ?? 7.2);
      surfOpts.carveCenter = [cc.x, cc.y, cc.z];
      surfOpts.carveRadius = bundle.cfg.carveRadius ?? 10.6;
    } else if (useCarve && bundle.cfg.carveMode === 'halfplane') {
      surfOpts.carveHalfDir = bundle.cfg.cameraDir;
      surfOpts.carveHalfOffset = bundle.cfg.carveHalfOffset ?? 0.4;
    }

    const geometry = buildMolecularSurfaceGeometry(surfaceAtoms, surfOpts);
    this._putBundleSurfaceCache(bundle, cacheKey, { geometry, metrics: null });
    this.surfaceMetrics = null;
    return geometry;
  }

  _putLigandSurfaceCache(bundle, cacheKey, geo) {
    if (!bundle) return;
    if (!bundle.ligandSurfaceCache) bundle.ligandSurfaceCache = new Map();
    if (bundle.ligandSurfaceCache.has(cacheKey)) {
      const prev = bundle.ligandSurfaceCache.get(cacheKey);
      bundle.ligandSurfaceCache.delete(cacheKey);
      if (prev && prev !== geo) {
        if (prev.boundsTree) prev.boundsTree = null;
        prev.dispose?.();
      }
    }
    const activeGeos = new Set();
    if (this.activeSceneGroup) {
      this.activeSceneGroup.traverse((o) => {
        if (o.isMesh && o.geometry) activeGeos.add(o.geometry);
      });
    }
    while (bundle.ligandSurfaceCache.size >= 4) {
      let evictedKey = null;
      let evictedGeo = null;
      for (const [k, v] of bundle.ligandSurfaceCache.entries()) {
        if (!activeGeos.has(v)) {
          evictedKey = k;
          evictedGeo = v;
          break;
        }
      }
      if (evictedKey === null) break;
      bundle.ligandSurfaceCache.delete(evictedKey);
      if (evictedGeo) {
        if (evictedGeo.boundsTree) evictedGeo.boundsTree = null;
        evictedGeo.dispose?.();
      }
    }
    bundle.ligandSurfaceCache.set(cacheKey, geo);
  }

  async _ensureLigandGeometryForAppearance(
    bundle,
    appearance,
    { forceBuildSurface = false, forceBuildCrystalRef = false } = {}
  ) {
    if (!bundle) return;
    const targetStyle = appearance?.ligandStyle || 'ball-and-stick';
    if (bundle.builtLigandStyle !== targetStyle) {
      const prevBase = bundle.ligandByElem;
      bundle.ligandByElem = buildLigandGeometryByElement(bundle.parsed.ligandAtoms, {
        style: targetStyle,
        isCrystalRef: false,
      });
      if (prevBase) {
        for (const geo of prevBase.values()) {
          if (geo?.boundsTree) geo.boundsTree = null;
          geo?.dispose?.();
        }
      }
      if (bundle.activePoseAtoms?.length) {
        const prevActive = bundle.activeLigandByElem;
        bundle.activeLigandByElem = buildLigandGeometryByElement(bundle.activePoseAtoms, {
          style: targetStyle,
          isCrystalRef: false,
        });
        if (prevActive) {
          for (const geo of prevActive.values()) {
            if (geo?.boundsTree) geo.boundsTree = null;
            geo?.dispose?.();
          }
        }
      }
      bundle.builtLigandStyle = targetStyle;
    }

    const targetCrystalStyle = appearance?.crystalLigandStyle || 'sticks';
    if (
      (bundle.showCrystalReference || bundle.hasCrystalReference || forceBuildCrystalRef) &&
      bundle.parsed.ligandAtoms?.length &&
      (!bundle.crystalRefByElem || bundle.builtCrystalRefStyle !== targetCrystalStyle)
    ) {
      const prevRef = bundle.crystalRefByElem;
      bundle.crystalRefByElem = buildLigandGeometryByElement(bundle.parsed.ligandAtoms, {
        style: targetCrystalStyle,
        isCrystalRef: true,
      });
      bundle.builtCrystalRefStyle = targetCrystalStyle;
      if (prevRef) {
        for (const geo of prevRef.values()) {
          if (geo?.boundsTree) geo.boundsTree = null;
          geo?.dispose?.();
        }
      }
    }

    if (targetStyle !== 'surface' || (!appearance?.components?.ligand?.visible && !forceBuildSurface)) {
      bundle.activeLigandSurfaceGeo = null;
      return;
    }

    const activeAtoms = bundle.activePoseAtoms?.length
      ? bundle.activePoseAtoms
      : bundle.parsed.ligandAtoms;
    if (!activeAtoms?.length) {
      bundle.activeLigandSurfaceGeo = null;
      return;
    }

    const ligSurfMode = appearance?.ligandSurfaceMode === 'vdw' ? 'vdw' : 'ses';
    const probeRadius = ligSurfMode === 'vdw' ? 0.0 : 1.4;
    const usePolarityUv =
      (appearance?.ligandSurfaceColorMode || 'polarity') === 'polarity' &&
      appearance?.components?.ligand?.colorMode !== 'uniform';
    const aoStrength = usePolarityUv ? 0 : Math.min(1, Math.max(0, Number(appearance?.ambientOcclusion ?? 0.62)));
    const aoTag = Math.round(aoStrength * 100);
    const poseKey = this.poseInfo
      ? `${this.poseInfo.runId}:${this._activeLigandId || 'native'}:${this.poseInfo.poseId}`
      : 'crystal';
    const sliceSpec = this._resolveActiveSliceSpec(appearance);
    const sliceKeyPart = sliceSpec ? `|sl:${sliceSpec.cacheTag}` : '';
    const cacheKey = `${ligSurfMode}|${usePolarityUv ? 'pol' : 'uv3d'}|ao${aoTag}|${poseKey}|${this._activeLigandId || 'native'}${sliceKeyPart}`;
    if (!bundle.ligandSurfaceCache) bundle.ligandSurfaceCache = new Map();
    const cached = bundle.ligandSurfaceCache.get(cacheKey);
    if (cached) {
      bundle.ligandSurfaceCache.delete(cacheKey);
      bundle.ligandSurfaceCache.set(cacheKey, cached);
      bundle.activeLigandSurfaceGeo = cached;
      return;
    }

    if (this._surfaceProvider) {
      try {
        const chunk = await this._surfaceProvider({
          complex_id: bundle.complexKey,
          scope: 'ligand',
          mode: ligSurfMode,
          probe_radius: probeRadius,
          resolution: 0.22,
          chains: null,
          carve_mode: 'none',
          centered_ligand_coords: this._activeCenteredLigandCoords || null,
          ligand_id: this._activeLigandId || null,
          smooth_passes: 6,
          slice_mode: sliceSpec?.rustMode || null,
          slice_normal: sliceSpec?.normal || null,
          slice_center: sliceSpec?.center || null,
          slice_offset: sliceSpec?.offset || 0,
          slice_thickness: sliceSpec?.thickness || 14,
          slice_invert: Boolean(sliceSpec?.invert),
        });
        if (chunk && chunk.positions && chunk.indices) {
          const geo = meshChunkToBufferGeometry(chunk, { useSasaUv: usePolarityUv, aoStrength });
          this._putLigandSurfaceCache(bundle, cacheKey, geo);
          bundle.activeLigandSurfaceGeo = geo;
          return;
        }
      } catch (err) {
        console.warn('[StudioEngine] Rust ligand surface fallback to local EDT:', err);
      }
    }

    const fallbackGeo = buildMolecularSurfaceGeometry(activeAtoms, {
      mode: ligSurfMode,
      probeRadius,
      resolution: 0.25,
      smoothPasses: 5,
      useSasaUv: usePolarityUv,
      aoStrength,
      slice: sliceSpec
        ? {
            mode: sliceSpec.rawMode,
            normal: sliceSpec.normal,
            center: sliceSpec.center,
            offset: sliceSpec.offset,
            thickness: sliceSpec.thickness,
            invert: sliceSpec.invert,
          }
        : null,
    });
    this._putLigandSurfaceCache(bundle, cacheKey, fallbackGeo);
    bundle.activeLigandSurfaceGeo = fallbackGeo;
  }

  setComplexFromPdb(
    complexKey,
    complexInput,
    {
      presetKey = null,
      sceneAppearance = null,
      resetCamera = true,
      cameraSnapshot = null,
      applyPresetVisibility = false,
      metalAtoms = null,
      forceRebuild = false,
    } = {}
  ) {
    this._pendingPose = null;
    this._pendingAppearance = null;
    return this._enqueueSceneOp(async () => {
      this.complexKey = complexKey;
      if (sceneAppearance) {
        this.sceneAppearance = normalizeSceneAppearance(sceneAppearance);
        this.presetKey = this.sceneAppearance.presetId;
      } else if (presetKey) {
        this.presetKey = presetKey;
        this.sceneAppearance = applyStylePresetToAppearance(this.sceneAppearance, presetKey, {
          applyVisibility: applyPresetVisibility,
          preserveLighting: false,
        });
      }

      this.stage = 'building-geometry';
      this.complete = false;
      this.oidnComplete = false;
      this.oidnProgress = 0;
      this.latestSamples = null;
      this.renderCompletedMs = null;
      this.poseInfo = null;
      this.surfaceMetrics = null;
      this._activeCenteredLigandCoords = null;
      this._activeLigandId = null;
      this._emitUpdate();

      let bundle = this.cachedBundles.get(complexKey);
      if (bundle && (forceRebuild || Boolean(metalAtoms))) {
        this._disposeBundle(bundle);
        this.cachedBundles.delete(complexKey);
        bundle = null;
      } else if (bundle && complexInput?.parsedComplex) {
        const incomingSig = `${complexInput.parsedComplex.protein_atoms?.length || 0}:${complexInput.parsedComplex.ligand_atoms?.length || 0}`;
        if (!bundle.sig.startsWith(incomingSig)) {
          this._disposeBundle(bundle);
          this.cachedBundles.delete(complexKey);
          bundle = null;
        }
      }
      if (!bundle) {
        bundle = this._buildBundleFromInput(complexKey, complexInput, { metalAtoms });
      } else {
        disposeGeometryMap(bundle.activeLigandByElem);
        bundle.activeLigandByElem = null;
        bundle.activePoseAtoms = null;
        bundle.activePocketKeySig = '';
        bundle.activeLigandSurfaceGeo = null;
        bundle.hasCrystalReference = false;
        bundle.showCrystalReference = false;
        bundle.hbondFromPose = false;
      }
      this.geometryBuildMs = bundle.buildMs;

      if (cameraSnapshot && this.camera && this.controls) {
        const snapBasis = computeBasisFromSnapshot(cameraSnapshot);
        const voMerged = normalizeViewOptics({
          ...this.sceneAppearance?.viewOptics,
          projection: cameraSnapshot.projection ?? this.sceneAppearance?.viewOptics?.projection,
          fovDeg: cameraSnapshot.fovDeg ?? this.sceneAppearance?.viewOptics?.fovDeg,
          orthoScale: cameraSnapshot.orthoScale ?? this.sceneAppearance?.viewOptics?.orthoScale,
        });
        this.sceneAppearance = normalizeSceneAppearance({
          ...this.sceneAppearance,
          viewOptics: voMerged,
        });
        this._applyCameraToControls(snapBasis, {
          fovDeg: voMerged.fovDeg,
          focusToOrigin: false,
        });
        await this._applySceneState(bundle, { resetCamera: false });
        return;
      }

      await this._applySceneState(bundle, { resetCamera });
    });
  }

  _isLightingOnlyAppearanceChange(prevApp, nextApp) {
    if (!prevApp || !nextApp) return false;
    if (prevApp.presetId !== nextApp.presetId) return false;
    const strip = (app) => {
      const {
        lighting: _l,
        shadowStrength: _ss,
        lightRig: _lr,
        background: _bg,
        backgroundHex: _bgh,
        ...rest
      } = app;
      return rest;
    };
    return JSON.stringify(strip(prevApp)) === JSON.stringify(strip(nextApp));
  }

  _canSyncLightsInPlace(env) {
    const expectedLights = env?.lights?.length || 0;
    if (!expectedLights || !this.activeLights?.length) return false;
    if (this.renderBackend === 'webgl2') {
      const dirCount = this.activeLights.filter((l) => l?.isDirectionalLight).length;
      return dirCount === expectedLights;
    }
    return this.activeLights.length === expectedLights;
  }

  _syncLightsInPlace(basis, env, bundle = null) {
    if (!basis || !env) return;
    const { anchor, rigScale, shadowHalf, shadowFar } = this._getProteinRigAnchorAndScale(bundle);
    if (this.renderBackend === 'webgl2') {
      const shStrength = Number.isFinite(Number(env.shadowStrength))
        ? Math.min(1.0, Math.max(0.0, Number(env.shadowStrength)))
        : 0.5;
      const scale =
        env.hdri === 'sculpted-studio'
          ? 0.115
          : env.hdri === 'light-lab'
            ? 0.24
            : 0.20;
      const shadowsEnabled = this.sceneAppearance?.castShadows !== false && shStrength > 0.02;
      const shadowsOn = Boolean(shadowsEnabled && this.renderer?.shadowMap?.enabled);
      let dirIdx = 0;
      for (const light of this.activeLights) {
        if (!light?.isDirectionalLight) continue;
        const lc = env.lights?.[dirIdx];
        const curIdx = dirIdx;
        dirIdx += 1;
        if (!lc) continue;
        const effInt = Number.isFinite(Number(lc.webglIntensity)) ? Number(lc.webglIntensity) : lc.intensity;
        const isOff = lc.enabled === false || effInt <= 0.0001;
        const intensity = isOff ? 0 : Math.min(4.2, Math.max(0.05, effInt * scale));
        light.color?.setHex?.(lc.color);
        light.intensity = intensity;
        light.visible = !isOff;
        const [sr, su, sf] = lc.studioPos;
        light.position
          .copy(anchor)
          .addScaledVector(basis.right, sr * rigScale)
          .addScaledVector(basis.up, su * rigScale)
          .addScaledVector(basis.forward, sf * rigScale);
        if (light.target) {
          light.target.position.copy(anchor);
          light.target.updateMatrixWorld(true);
        }
        if (curIdx === 0) {
          light.castShadow = Boolean(shadowsOn && !isOff);
          if (light.shadow) {
            const sizeScale = Number.isFinite(Number(lc.sizeScale)) ? Number(lc.sizeScale) : 1.0;
            light.shadow.radius = Math.round(Math.max(0.8, Math.min(12.0, (4.4 - shStrength * 3.1) * sizeScale)) * 10) / 10;
            if (light.shadow.camera) {
              light.shadow.camera.left = -shadowHalf;
              light.shadow.camera.right = shadowHalf;
              light.shadow.camera.top = shadowHalf;
              light.shadow.camera.bottom = -shadowHalf;
              light.shadow.camera.far = shadowFar;
              light.shadow.camera.updateProjectionMatrix?.();
            }
          }
        }
        light.updateMatrixWorld(true);
      }
      return;
    }

    for (let i = 0; i < env.lights.length; i += 1) {
      const lc = env.lights[i];
      const light = this.activeLights[i];
      if (!light) continue;
      light.color?.setHex?.(lc.color);
      light.intensity = lc.enabled === false ? 0 : lc.intensity;
      light.width = lc.w * rigScale;
      light.height = lc.h * rigScale;
      const [sr, su, sf] = lc.studioPos;
      light.position
        .copy(anchor)
        .addScaledVector(basis.right, sr * rigScale)
        .addScaledVector(basis.up, su * rigScale)
        .addScaledVector(basis.forward, sf * rigScale);
      light.lookAt(anchor);
      light.updateMatrixWorld(true);
    }
    if (this.triangles > 0 && this.pathTracer?.scene) {
      this.pathTracer.updateLights?.();
    }
  }

  _applyLightingOnlyUpdate(bundle) {
    const prevEnv = this.activeMatSet;
    const env = resolveStudioEnvironment(this.sceneAppearance);
    const envChanged =
      !prevEnv ||
      prevEnv.hdri !== env.hdri ||
      prevEnv.envIntensity !== env.envIntensity ||
      prevEnv.bgColor !== env.bgColor ||
      prevEnv.shadowStrength !== env.shadowStrength;

    this.activeMatSet = env;
    if (!envChanged && this._canSyncLightsInPlace(env)) {
      this._syncLightsInPlace(this.activeBasis, env, bundle);
    } else {
      this._applyLightingForBasis(this.activeBasis, {
        syncPathTracer: this.renderBackend === 'webgpu' && this.triangles > 0,
        bundle,
      });
    }

    if (this.renderer) {
      this.renderer.toneMapping = env.toneMapping;
      this.renderer.toneMappingExposure = env.exposure;
    }
    this._syncCameraProjectionParams(this.sceneAppearance.viewOptics, { env });

    if (this.renderBackend === 'webgl2') {
      const tRender0 = performance.now();
      this._renderWebGLNow();
      this.renderStartMs = tRender0;
      this.renderCompletedMs = Math.max(1, Math.round(performance.now() - tRender0));
      this.stage = this.triangles > 0 ? 'complete' : 'empty';
      this.complete = this.triangles > 0;
    } else if (this.triangles > 0) {
      this.complete = false;
      this.oidnComplete = false;
      this.oidnProgress = 0;
      this.latestSamples = null;
      this.renderCompletedMs = null;
      this.renderStartMs = performance.now();
      this.stage = 'rendering';
      this._renderStudioFogOverlay();
    }
    this._emitUpdate();
  }

  setSceneAppearance(appearance, { resetCamera = false } = {}) {
    this._pendingAppearance = {
      appearance,
      resetCamera: Boolean(this._pendingAppearance?.resetCamera || resetCamera),
    };
    if (this._appearanceDrainPromise) {
      return this._appearanceDrainPromise;
    }
    const drain = this._enqueueSceneOp(async () => {
      while (this._pendingAppearance && !this._disposed) {
        const next = this._pendingAppearance;
        this._pendingAppearance = null;
        const prevAppearance = this.sceneAppearance ? normalizeSceneAppearance(this.sceneAppearance) : null;
        const nextAppearance = normalizeSceneAppearance(next.appearance);
        this.sceneAppearance = nextAppearance;
        this.presetKey = this.sceneAppearance.presetId;
        const bundle = this.cachedBundles.get(this.complexKey);
        if (!bundle) continue;
        bundle.showCrystalReference = Boolean(
          bundle.hasCrystalReference && this.sceneAppearance.components.crystalLigand?.visible
        );

        const canFastLightUpdate =
          !next.resetCamera &&
          Boolean(this.activeSceneGroup && this.activeBasis && this.scene) &&
          (this.renderBackend === 'webgl2' || Boolean(this.pathTracer?.scene)) &&
          this._isLightingOnlyAppearanceChange(prevAppearance, nextAppearance);

        if (canFastLightUpdate) {
          this._applyLightingOnlyUpdate(bundle);
          continue;
        }

        this._syncBundleResidueOverrides(bundle, this.sceneAppearance);

        await this._applySceneState(bundle, { resetCamera: next.resetCamera });
        if (this._pendingAppearance) {
          this._sceneBusy = false;
          try {
            await this._waitForCompilerIdle();
          } finally {
            this._sceneBusy = true;
          }
        }
      }
    }).finally(() => {
      if (this._appearanceDrainPromise === drain) {
        this._appearanceDrainPromise = null;
      }
    });
    this._appearanceDrainPromise = drain;
    return drain;
  }

  setPreset(
    presetKey,
    {
      resetCamera = false,
      applyVisibility = false,
      activeSceneSnapshot = null,
      preserveLighting = true,
    } = {}
  ) {
    this._pendingAppearance = null;
    return this._enqueueSceneOp(async () => {
      this.presetKey = presetKey;
      this.sceneAppearance = applyStylePresetToAppearance(this.sceneAppearance, presetKey, {
        applyVisibility,
        activeSceneSnapshot,
        preserveLighting,
      });
      const bundle = this.cachedBundles.get(this.complexKey);
      if (!bundle) return;
      bundle.showCrystalReference = Boolean(
        bundle.hasCrystalReference && this.sceneAppearance.components.crystalLigand?.visible
      );
      await this._applySceneState(bundle, { resetCamera });
    });
  }

  setLabelLayer(labelLayer) {
    this._labelLayerEl = labelLayer || null;
    this._renderStudioOverlayLabels();
  }

  setOverlayLabels(spec = {}) {
    if (!spec || typeof spec !== 'object') return;
    this._overlayLabels = {
      residueLabels: Array.isArray(spec.residueLabels)
        ? spec.residueLabels
        : this._overlayLabels.residueLabels,
      measurements: Array.isArray(spec.measurements)
        ? spec.measurements
        : this._overlayLabels.measurements,
      style: spec.style || this._overlayLabels.style || 'halo',
      fontSize: Number.isFinite(Number(spec.fontSize))
        ? Number(spec.fontSize)
        : this._overlayLabels.fontSize || 12,
      color: spec.color || this._overlayLabels.color || '#16202e',
      visible: spec.visible !== undefined ? Boolean(spec.visible) : this._overlayLabels.visible,
    };
    this._renderStudioOverlayLabels();
  }

  _projectCrystalCoordToScreen(coords, width, height) {
    if (!this.camera || !Array.isArray(coords) || coords.length < 3 || width <= 0 || height <= 0) {
      return null;
    }
    const c = this.getLigandCentroid();
    const v = new THREE.Vector3(
      Number(coords[0]) - c[0],
      Number(coords[1]) - c[1],
      Number(coords[2]) - c[2]
    );
    this.camera.updateMatrixWorld(true);
    v.project(this.camera);
    if (!Number.isFinite(v.x) || !Number.isFinite(v.y) || v.z < -1 || v.z > 1) {
      return null;
    }
    const x = (v.x * 0.5 + 0.5) * width;
    const y = (-v.y * 0.5 + 0.5) * height;
    if (x < -80 || x > width + 80 || y < -40 || y > height + 40) {
      return null;
    }
    return { x, y };
  }

  _computeMeasurementScreenPos(m, width, height) {
    if (!m || !Array.isArray(m.atoms) || m.atoms.length < 2) return null;
    if (m.kind === 'angle' && m.atoms.length >= 3) {
      const pB = m.atoms[1].coords;
      const pA = m.atoms[0].coords;
      const pC = m.atoms[2].coords;
      const vA = new THREE.Vector3(pA[0] - pB[0], pA[1] - pB[1], pA[2] - pB[2]).normalize();
      const vC = new THREE.Vector3(pC[0] - pB[0], pC[1] - pB[1], pC[2] - pB[2]).normalize();
      const bis = vA.add(vC);
      if (bis.lengthSq() > 1e-6) bis.normalize();
      else bis.set(0, 1, 0);
      return this._projectCrystalCoordToScreen(
        [pB[0] + bis.x * 0.9, pB[1] + bis.y * 0.9, pB[2] + bis.z * 0.9],
        width,
        height
      );
    }
    const a = m.atoms[0].coords;
    const b = m.atoms[1].coords;
    return this._projectCrystalCoordToScreen(
      [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5],
      width,
      height
    );
  }

  _renderStudioOverlayLabels() {
    const layer = this._labelLayerEl;
    if (!layer) return;
    if (!this.camera || !this.canvas || this._disposed || !this._overlayLabels.visible) {
      for (let i = 0; i < layer.children.length; i++) {
        layer.children[i].style.display = 'none';
      }
      return;
    }

    const width = this.canvas.clientWidth || this.canvas.width || 0;
    const height = this.canvas.clientHeight || this.canvas.height || 0;
    if (width <= 0 || height <= 0) {
      for (let i = 0; i < layer.children.length; i++) {
        layer.children[i].style.display = 'none';
      }
      return;
    }

    const rawResItems = this._overlayLabels.residueLabels || [];
    const roHiddenSet = new Set(normalizeResidueOverrides(this.sceneAppearance?.residueOverrides).hidden);
    const resItems = roHiddenSet.size > 0
      ? rawResItems.filter((lbl) => {
          const rk = normalizeResidueKey(lbl.key);
          return !rk || !roHiddenSet.has(rk);
        })
      : rawResItems;
    const measItems = this._overlayLabels.measurements || [];
    const total = resItems.length + measItems.length;

    while (layer.children.length < total) {
      const el = document.createElement('div');
      Object.assign(el.style, {
        position: 'absolute',
        left: '0',
        top: '0',
        pointerEvents: 'none',
        whiteSpace: 'nowrap',
        display: 'none',
        fontFamily: '"Segoe UI", system-ui, -apple-system, sans-serif',
      });
      layer.appendChild(el);
    }
    for (let i = total; i < layer.children.length; i++) {
      layer.children[i].style.display = 'none';
    }

    let idx = 0;
    const styleKind = this._overlayLabels.style || 'halo';
    const fontSize = this._overlayLabels.fontSize || 12;
    const textColor = this._overlayLabels.color || '#16202e';

    for (const lbl of resItems) {
      const el = layer.children[idx++];
      const pos = this._projectCrystalCoordToScreen(lbl.coords, width, height);
      if (!pos) {
        el.style.display = 'none';
        continue;
      }
      el.textContent = lbl.text;
      el.style.fontSize = `${fontSize}px`;
      el.style.fontWeight = '700';
      el.style.color = textColor;
      if (styleKind === 'pill') {
        el.style.background = 'rgba(255, 255, 255, 0.94)';
        el.style.border = '1px solid #c2ccda';
        el.style.borderRadius = '999px';
        el.style.padding = '1px 6px';
        el.style.boxShadow = '0 1px 4px rgba(15, 23, 42, 0.14)';
        el.style.textShadow = 'none';
      } else {
        el.style.background = 'transparent';
        el.style.border = 'none';
        el.style.borderRadius = '0';
        el.style.padding = '0';
        el.style.boxShadow = 'none';
        el.style.textShadow =
          '0 0 3px #ffffff, 1px 0 2px #ffffff, -1px 0 2px #ffffff, 0 1px 2px #ffffff, 0 -1px 2px #ffffff';
      }
      el.style.transform = `translate(${pos.x.toFixed(1)}px, ${pos.y.toFixed(1)}px) translate(-50%, -135%)`;
      el.style.display = 'block';
    }

    for (const m of measItems) {
      const el = layer.children[idx++];
      const pos = this._computeMeasurementScreenPos(m, width, height);
      if (!pos) {
        el.style.display = 'none';
        continue;
      }
      const isAngle = String(m.kind || '').toLowerCase() === 'angle';
      const accent = isAngle ? '#0f766e' : '#6d28d9';
      el.textContent = m.label || '';
      el.style.fontSize = '11px';
      el.style.fontWeight = '600';
      el.style.color = accent;
      el.style.background = 'rgba(255, 255, 255, 0.95)';
      el.style.border = `1px solid ${accent}`;
      el.style.borderRadius = '999px';
      el.style.padding = '2px 7px';
      el.style.boxShadow = '0 2px 6px rgba(15, 23, 42, 0.12)';
      el.style.textShadow = 'none';
      el.style.transform = `translate(${pos.x.toFixed(1)}px, ${pos.y.toFixed(1)}px) translate(-50%, -50%)`;
      el.style.display = 'block';
    }
  }

  /**
   * Returns `[cx, cy, cz]` of the active complex's original PDB ligand centroid
   * so `@kite-studio/scene` can convert seamlessly between Mol* crystal coordinates
   * and StudioEngine's ligand-centered coordinate frame.
   */
  getLigandCentroid() {
    const bundle = this.cachedBundles.get(this.complexKey);
    const c = bundle?.parsed?.originalCentroid || bundle?.parsed?.center;
    if (!c) return [0, 0, 0];
    return [c.x, c.y, c.z];
  }

  /**
   * Returns `{ position, target, up, fovDeg, projection, orthoScale }` in StudioEngine's ligand-centered coordinate frame.
   */
  getCameraSnapshot() {
    if (!this.camera || !this.controls) return null;
    this.camera.updateMatrixWorld(true);
    const actualUp = new THREE.Vector3(0, 1, 0)
      .applyQuaternion(this.camera.quaternion)
      .normalize();
    const vo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
    return {
      position: [this.camera.position.x, this.camera.position.y, this.camera.position.z],
      target: [this.controls.target.x, this.controls.target.y, this.controls.target.z],
      up: [actualUp.x, actualUp.y, actualUp.z],
      fovDeg: this._perspCamera ? this._perspCamera.fov : (this.camera.fov ?? vo.fovDeg),
      projection: this.camera.isOrthographicCamera ? 'orthographic' : 'perspective',
      orthoScale: vo.orthoScale,
    };
  }

  _syncCameraProjectionParams(voInput = this.sceneAppearance?.viewOptics, { env = this.activeMatSet } = {}) {
    if (!this.camera || !this.controls) return false;
    const vo = normalizeViewOptics(voInput);
    const wantsOrtho = vo.projection === 'orthographic';
    const targetCam = wantsOrtho && this._orthoCamera ? this._orthoCamera : (this._perspCamera || this.camera);
    let swapped = false;

    if (targetCam && this.camera !== targetCam) {
      targetCam.position.copy(this.camera.position);
      targetCam.up.copy(this.camera.up);
      targetCam.quaternion.copy(this.camera.quaternion);
      targetCam.zoom = 1;
      const savedTarget = this.controls.target.clone();
      this.camera = targetCam;
      this._initTrackballControls(this.canvas, savedTarget);
      if (this.renderBackend === 'webgpu' && this.pathTracer?.scene) {
        this.pathTracer.setCamera(this.camera);
      }
      swapped = true;
    }

    const w = this._logicalWidth || this.canvas?.clientWidth || this.canvas?.width || 800;
    const h = this._logicalHeight || this.canvas?.clientHeight || this.canvas?.height || 600;
    const aspect = Math.max(0.1, w / Math.max(1, h));

    if (this._perspCamera) {
      this._perspCamera.fov = vo.fovDeg;
      this._perspCamera.aspect = aspect;
      this._perspCamera.fStop = vo.dofEnabled ? vo.dofFStop : (env?.fStop ?? 16.0);
    }
    if (this._orthoCamera) {
      const halfH = Math.max(2, vo.orthoScale * 0.5);
      const halfW = halfH * aspect;
      this._orthoCamera.top = halfH;
      this._orthoCamera.bottom = -halfH;
      this._orthoCamera.left = -halfW;
      this._orthoCamera.right = halfW;
      this._orthoCamera.zoom = 1;
    }

    const dist = this.camera.position.distanceTo(this.controls.target);
    if (vo.slabEnabled) {
      const nearOff = Math.min(vo.slabNearOffset, vo.slabFarOffset - 0.5);
      const farOff = Math.max(vo.slabFarOffset, nearOff + 0.5);
      this.camera.near = Math.max(0.2, dist + nearOff);
      this.camera.far = Math.max(this.camera.near + 0.5, dist + farOff);
    } else {
      this.camera.near = 0.2;
      this.camera.far = Math.max(500, Math.ceil(dist * 4));
    }
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld(true);
    this._syncCameraFocusDistance();
    return swapped;
  }

  _syncWebglClippingPlanes(voInput = this.sceneAppearance?.viewOptics) {
    if (this.renderBackend !== 'webgl2' || !this.renderer) return;
    const vo = normalizeViewOptics(voInput);
    const clipSpec = buildStudioClipPlanes(vo, this.getCameraSnapshot(), {
      includeSlab: vo.slabEnabled,
      includeSlice: vo.sliceMode !== 'none' && vo.sliceAffectAtoms,
      sliceCenter: this._getActiveSliceCenter(),
    });
    if ('clippingPlanes' in this.renderer) {
      this.renderer.clippingPlanes =
        clipSpec.isActive && !clipSpec.invertedSlab && !clipSpec.sphere
          ? clipSpec.planes
          : [];
    }
  }

  _scheduleViewSliceRebuildOnSettle() {
    const vo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
    if (!vo.sliceMode || vo.sliceMode === 'none') return;
    if (vo.sliceMode !== 'view-plane' && vo.sliceMode !== 'view-slab' && vo.sliceMode !== 'pocket-sphere') return;
    const snap = this.getCameraSnapshot();
    if (!snap) return;
    const fx = snap.target[0] - snap.position[0];
    const fy = snap.target[1] - snap.position[1];
    const fz = snap.target[2] - snap.position[2];
    const fLen = Math.hypot(fx, fy, fz) || 1;
    const fwd = [fx / fLen, fy / fLen, fz / fLen];
    if (this._lastViewForward) {
      const dot = fwd[0] * this._lastViewForward[0] + fwd[1] * this._lastViewForward[1] + fwd[2] * this._lastViewForward[2];
      if (dot > 0.998) return;
    }
    this._lastViewForward = fwd;
    const bundle = this.cachedBundles.get(this.complexKey);
    if (!bundle) return;
    if (this._sliceRebuildTimer) clearTimeout(this._sliceRebuildTimer);
    this._sliceRebuildTimer = setTimeout(() => {
      this._sliceRebuildTimer = null;
      if (this._disposed) return;
      this._enqueueSceneOp(async () => {
        const b = this.cachedBundles.get(this.complexKey);
        if (b && !this._disposed) {
          await this._applySceneState(b, { resetCamera: false });
        }
      });
    }, 110);
  }

  _applyCameraToControls(basis, { fovDeg = null, focusToOrigin = false } = {}) {
    if (!this.camera || !this.controls) return;
    this._levelAnim = null;
    this._pointerDragging = false;
    this._wheelActive = false;
    this._pendingCameraSettle = false;
    const curVo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
    const resolvedFov = Number.isFinite(fovDeg) && fovDeg >= 10 && fovDeg <= 120 ? fovDeg : curVo.fovDeg;
    if (Number.isFinite(fovDeg) && fovDeg >= 10 && fovDeg <= 120 && Math.abs(resolvedFov - curVo.fovDeg) > 0.05) {
      this.sceneAppearance = normalizeSceneAppearance({
        ...this.sceneAppearance,
        viewOptics: { ...curVo, fovDeg: resolvedFov },
      });
    }
    if (this._perspCamera) this._perspCamera.fov = resolvedFov;
    const distToTarget = basis.pos.distanceTo(basis.target);
    const distToOrigin = basis.pos.length();
    const defaultFocusDist = Math.max(1.0, focusToOrigin ? distToOrigin : (distToTarget || distToOrigin));

    this._suppressControlsChange = true;
    try {
      this.camera.up.copy(basis.up);
      this.camera.position.copy(basis.pos);
      this.camera.lookAt(basis.target);
      this._initTrackballControls(this.canvas, basis.target);
      this.camera.up.copy(basis.up);
      this.camera.position.copy(basis.pos);
      this.camera.lookAt(basis.target);
      if (this.controls) {
        this.controls.target.copy(basis.target);
        this.controls.update();
      }
      this._syncCameraProjectionParams(this.sceneAppearance?.viewOptics);
      if (this.trackOrbitCenterFocus && !Array.isArray(this.focusWorldPoint)) {
        const voNow = normalizeViewOptics(this.sceneAppearance?.viewOptics);
        const fDist = Math.max(0.5, defaultFocusDist + voNow.focusOffset);
        if (this._perspCamera) this._perspCamera.focusDistance = fDist;
        if ('focusDistance' in this.camera) this.camera.focusDistance = fDist;
      }
      this.activeBasis = basis;
    } finally {
      this._suppressControlsChange = false;
    }
  }

  _applyLightingForBasis(basis, { lookTarget = null, syncPathTracer = false, bundle = null } = {}) {
    const matSet = this.activeMatSet;
    if (!matSet || !this.scene) return;

    this.activeBasis = basis;
    const { anchor, rigScale, shadowHalf, shadowFar } = this._getProteinRigAnchorAndScale(bundle);
    const aimPoint = lookTarget || anchor;
    const prevEnvTex = this.activeEnvTex;
    const prevEnvPmrem = this._activeEnvPMREM;

    if (this.renderBackend === 'webgl2') {
      const rawEnvTex = createStudioHDRI(matSet.hdri, basis);
      let pmremTarget = null;
      if (this._pmremGenerator) {
        try {
          pmremTarget = this._pmremGenerator.fromEquirectangular(rawEnvTex);
        } catch {
          pmremTarget = null;
        }
      }
      rawEnvTex.dispose();
      this.activeEnvTex = null;
      this._activeEnvPMREM = pmremTarget;
      this._lastEnvBasisForward = [basis.forward.x, basis.forward.y, basis.forward.z];
      this._lastEnvBasisUp = [basis.up.x, basis.up.y, basis.up.z];
      this.scene.environment = pmremTarget ? pmremTarget.texture : null;
      this.scene.environmentIntensity = (matSet.envIntensity ?? 1.0) * 0.85;
      this.scene.background = new THREE.Color(matSet.bgColor);

      if (prevEnvTex) {
        prevEnvTex.dispose();
      }
      if (prevEnvPmrem && prevEnvPmrem !== pmremTarget) {
        prevEnvPmrem.dispose();
      }

      for (const l of this.activeLights) {
        if (l.target) {
          this.scene.remove(l.target);
        }
        this.scene.remove(l);
        l.dispose?.();
      }
      this.activeLights = [];

      const [skyColor, groundColor, baseHemiIntensity] =
        matSet.hdri === 'sculpted-studio'
          ? [0xfffbf4, 0x8f7a66, 0.36]
          : matSet.hdri === 'light-lab'
            ? [0xffffff, 0xd8e2ef, 0.65]
            : matSet.hdri === 'dark-jewel'
              ? [0xdbeafe, 0x162030, 0.42]
              : [0xfff6eb, 0x2d3440, 0.48];
      const shStrength = Number.isFinite(Number(matSet.shadowStrength))
        ? Math.min(1.0, Math.max(0.0, Number(matSet.shadowStrength)))
        : 0.5;
      const shT = (shStrength - 0.5) * 2.0;
      const hemiMult = shT >= 0 ? 1.0 - 0.58 * shT : 1.0 + 0.30 * (-shT);
      const hemi = new THREE.HemisphereLight(skyColor, groundColor, baseHemiIntensity * hemiMult);
      this.scene.add(hemi);
      this.activeLights.push(hemi);

      const scale =
        matSet.hdri === 'sculpted-studio'
          ? 0.115
          : matSet.hdri === 'light-lab'
            ? 0.24
            : 0.20;
      const shadowsEnabled = this.sceneAppearance?.castShadows !== false && shStrength > 0.02;
      const shadowsOn = Boolean(shadowsEnabled && this.renderer?.shadowMap?.enabled);
      const baseShadowBlur = 4.4 - shStrength * 3.1;
      for (let i = 0; i < matSet.lights.length; i++) {
        const lc = matSet.lights[i];
        const effInt = Number.isFinite(Number(lc.webglIntensity)) ? Number(lc.webglIntensity) : lc.intensity;
        const isOff = lc.enabled === false || effInt <= 0.0001;
        const intensity = isOff ? 0 : Math.min(4.2, Math.max(0.05, effInt * scale));
        const light = new THREE.DirectionalLight(lc.color, intensity);
        light.visible = !isOff;
        const [sr, su, sf] = lc.studioPos;
        const worldPos = anchor
          .clone()
          .addScaledVector(basis.right, sr * rigScale)
          .addScaledVector(basis.up, su * rigScale)
          .addScaledVector(basis.forward, sf * rigScale);
        light.position.copy(worldPos);
        light.target.position.copy(aimPoint);
        this.scene.add(light.target);
        light.target.updateMatrixWorld(true);
        if (i === 0 && shadowsOn && !isOff) {
          const sizeScale = Number.isFinite(Number(lc.sizeScale)) ? Number(lc.sizeScale) : 1.0;
          light.castShadow = true;
          light.shadow.mapSize.set(2048, 2048);
          light.shadow.camera.left = -shadowHalf;
          light.shadow.camera.right = shadowHalf;
          light.shadow.camera.top = shadowHalf;
          light.shadow.camera.bottom = -shadowHalf;
          light.shadow.camera.near = 1;
          light.shadow.camera.far = shadowFar;
          light.shadow.bias = -0.0003;
          light.shadow.normalBias = 0.03;
          light.shadow.radius = Math.round(Math.max(0.8, Math.min(12.0, baseShadowBlur * sizeScale)) * 10) / 10;
        }
        light.updateMatrixWorld(true);
        this.scene.add(light);
        this.activeLights.push(light);
      }
      return;
    }

    this.activeEnvTex = createStudioHDRI(matSet.hdri, basis);
    this._activeEnvPMREM = null;
    this._lastEnvBasisForward = [basis.forward.x, basis.forward.y, basis.forward.z];
    this._lastEnvBasisUp = [basis.up.x, basis.up.y, basis.up.z];
    this.scene.environment = this.activeEnvTex;
    this.scene.environmentIntensity = matSet.envIntensity;
    this.scene.background = new THREE.Color(matSet.bgColor);

    if (this.activeLights.length !== matSet.lights.length) {
      for (const l of this.activeLights) {
        if (l.target) {
          this.scene.remove(l.target);
        }
        this.scene.remove(l);
        l.dispose?.();
      }
      this.activeLights = [];
      for (const lc of matSet.lights) {
        const light = new ShapedAreaLight(lc.color, lc.intensity, lc.w * rigScale, lc.h * rigScale);
        light.isCircular = true;
        light.visibleToCameraRays = false;
        this.scene.add(light);
        this.activeLights.push(light);
      }
    }

    for (let i = 0; i < matSet.lights.length; i++) {
      const lc = matSet.lights[i];
      const light = this.activeLights[i];
      light.color.setHex(lc.color);
      light.intensity = lc.intensity;
      light.width = lc.w * rigScale;
      light.height = lc.h * rigScale;
      const [sr, su, sf] = lc.studioPos;
      const worldPos = anchor
        .clone()
        .addScaledVector(basis.right, sr * rigScale)
        .addScaledVector(basis.up, su * rigScale)
        .addScaledVector(basis.forward, sf * rigScale);
      light.position.copy(worldPos);
      light.lookAt(aimPoint);
      light.updateMatrixWorld(true);
    }

    if (syncPathTracer && this.pathTracer && this.pathTracer.scene) {
      this.pathTracer.updateEnvironment();
      this.pathTracer.updateLights();
    }
    if (prevEnvTex) {
      prevEnvTex.dispose();
    }
    if (prevEnvPmrem) {
      prevEnvPmrem.dispose();
    }
  }

  /**
   * Apply a Studio-space camera snapshot `{ position, target, up, fovDeg }` (e.g. synced from Mol*),
   * realign the studio HDRI & lighting rig to the new view, update focusDistance, and reset
   * path-tracer accumulation (or re-render in WebGL2 fallback) without rebuilding BVHs.
   */
  applyCameraSnapshot(snapshot) {
    if (!snapshot || !this.camera || !this.controls) {
      return Promise.resolve(this.getCameraSnapshot());
    }

    const applyNow = (skipRebuildRender = false) => {
      if (this._disposed || !this.camera || !this.controls) {
        return { snapshot: null, needsGeometryRebuild: false };
      }
      const prevForward = this._lastViewForward ? [...this._lastViewForward] : null;
      const prevCamDist = this.camera.position.distanceTo(this.controls.target);
      const prevVo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
      const nextVo = normalizeViewOptics({
        ...prevVo,
        projection: snapshot.projection ?? prevVo.projection,
        fovDeg: snapshot.fovDeg ?? prevVo.fovDeg,
        orthoScale: snapshot.orthoScale ?? prevVo.orthoScale,
      });
      this.sceneAppearance = normalizeSceneAppearance({
        ...this.sceneAppearance,
        viewOptics: nextVo,
      });
      const basis = computeBasisFromSnapshot(snapshot);
      this._applyCameraToControls(basis, {
        fovDeg: nextVo.fovDeg,
        focusToOrigin: false,
      });
      this._syncWebglClippingPlanes(nextVo);

      const fwdVec = new THREE.Vector3().subVectors(this.controls.target, this.camera.position);
      const newCamDist = fwdVec.length() || 42;
      fwdVec.divideScalar(newCamDist);
      const fwd = [fwdVec.x, fwdVec.y, fwdVec.z];
      const dotFwd = prevForward
        ? fwd[0] * prevForward[0] + fwd[1] * prevForward[1] + fwd[2] * prevForward[2]
        : -1;
      const dirChanged = !prevForward || dotFwd < 0.9995;
      const viewSliceActive =
        nextVo.sliceMode === 'view-plane' ||
        nextVo.sliceMode === 'view-slab' ||
        (nextVo.sliceMode === 'pocket-sphere' && Math.abs(nextVo.sliceOffset) > 1e-4);
      const webgpuSlabMoved =
        this.renderBackend === 'webgpu' &&
        nextVo.slabEnabled &&
        (dirChanged || Math.abs(newCamDist - prevCamDist) > 0.05);

      const hasActiveScene = Boolean(
        this.triangles > 0 &&
          this.activeSceneGroup &&
          this.activeMatSet &&
          (this.renderBackend === 'webgl2' || (this.pathTracer && this.pathTracer.scene))
      );
      const needsGeometryRebuild = Boolean(
        hasActiveScene &&
          this.cachedBundles.get(this.complexKey) &&
          ((viewSliceActive && dirChanged) || webgpuSlabMoved)
      );

      if (this.activeMatSet) {
        this._applyLightingForBasis(basis, {
          syncPathTracer: hasActiveScene && !needsGeometryRebuild && this.renderBackend === 'webgpu',
        });
      }

      if (hasActiveScene && (!needsGeometryRebuild || !skipRebuildRender)) {
        this._cameraEpoch += 1;
        this._ptRenderEpoch = this._cameraEpoch;
        this.latestSamples = null;
        if (this.renderBackend === 'webgl2') {
          const t0 = performance.now();
          this.renderStartMs = t0;
          this._renderWebGLNow();
          this.renderCompletedMs = Math.max(1, Math.round(performance.now() - t0));
          this.stage = 'complete';
          this.complete = true;
          this.oidnComplete = false;
          this.oidnProgress = 0;
        } else {
          this.complete = false;
          this.oidnComplete = false;
          this.oidnProgress = 0;
          this.renderCompletedMs = null;
          this.renderStartMs = performance.now();
          this.stage = 'rendering';
          this.pathTracer.updateCamera();
        }
        this._renderStudioOverlayLabels();
        this._renderStudioFogOverlay();
        this._emitUpdate();
      }
      return { snapshot: this.getCameraSnapshot(), needsGeometryRebuild };
    };

    const runInQueue = () =>
      this._enqueueSceneOp(async () => {
        const res = applyNow(true);
        if (res?.needsGeometryRebuild) {
          const b = this.cachedBundles.get(this.complexKey);
          if (b && !this._disposed) {
            await this._applySceneState(b, { resetCamera: false });
          }
        }
        return this.getCameraSnapshot();
      });

    if (this._sceneBusy) {
      return runInQueue();
    }
    const immediate = applyNow(false);
    if (immediate?.needsGeometryRebuild) {
      return this._enqueueSceneOp(async () => {
        const b = this.cachedBundles.get(this.complexKey);
        if (b && !this._disposed) {
          await this._applySceneState(b, { resetCamera: false });
        }
        return this.getCameraSnapshot();
      });
    }
    return Promise.resolve(immediate?.snapshot ?? null);
  }

  _disposeActiveMaterials() {
    if (this.activeSceneGroup) {
      this.scene.remove(this.activeSceneGroup);
      this.activeSceneGroup.traverse((o) => {
        if (o.isMesh && o.material) {
          if (Array.isArray(o.material)) {
            o.material.forEach((m) => m.dispose());
          } else {
            o.material.dispose();
          }
        }
      });
      this.activeSceneGroup = null;
      this.activeLigandGroup = null;
    }
    if (Array.isArray(this._clippedMeshClones) && this._clippedMeshClones.length > 0) {
      for (const cg of this._clippedMeshClones) {
        if (cg.boundsTree) cg.boundsTree = null;
        cg.dispose?.();
      }
      this._clippedMeshClones = [];
    }
    for (const l of this.activeLights) {
      if (l.target) {
        this.scene.remove(l.target);
      }
      this.scene.remove(l);
      l.dispose?.();
    }
    this.activeLights = [];
    if (this.activeEnvTex) {
      this.activeEnvTex.dispose();
      this.activeEnvTex = null;
    }
    if (this._activeEnvPMREM) {
      this._activeEnvPMREM.dispose();
      this._activeEnvPMREM = null;
    }
    this.activeMatSet = null;
  }

  _buildLigandGroup(
    bundle,
    appearance,
    {
      includeLigand,
      includeCrystalLigand,
      includeHbonds,
    } = {}
  ) {
    const comp = appearance.components;
    const isWebGL2 = this.renderBackend === 'webgl2';
    const shadowsEnabled = appearance?.castShadows !== false;
    const shadowsOn = Boolean(isWebGL2 && shadowsEnabled && this.renderer?.shadowMap?.enabled);
    const ligGroup = new THREE.Group();
    ligGroup.name = 'LigandAndHBonds';
    const emitLigand = includeLigand !== undefined ? Boolean(includeLigand) : Boolean(comp.ligand?.visible);
    const emitCrystalRef = Boolean(
      bundle.crystalRefByElem &&
        (includeCrystalLigand !== undefined
          ? Boolean(includeCrystalLigand)
          : bundle.hasCrystalReference &&
            bundle.showCrystalReference &&
            comp.crystalLigand?.visible)
    );
    const emitHbonds = Boolean(
      bundle.hbondGeometry &&
        (includeHbonds !== undefined ? Boolean(includeHbonds) : Boolean(comp.hbonds?.visible))
    );
    if (emitLigand) {
      const ligSpec = comp.ligand;
      const isSurfaceOnly = Boolean(
        appearance?.ligandStyle === 'surface' && bundle.activeLigandSurfaceGeo
      );
      if (!isSurfaceOnly) {
        const ligMap = bundle.activeLigandByElem || bundle.ligandByElem;
        for (const [elem, geo] of ligMap) {
          const mat = createComponentMaterial(ligSpec, {
            element: elem,
            componentId: 'ligand',
            renderBackend: this.renderBackend,
          });
          const m = new THREE.Mesh(
            this._maybeClipMeshGeometry(geo, { isSurface: false, appearance }),
            mat
          );
          m.name = `Ligand_${elem}`;
          m.userData = {
            kiteComponent: 'ligand',
            kiteElement: elem,
            kiteMeshKey: m.name,
          };
          m.visibleToShadowRays = shadowsEnabled && !mat.transparent;
          if (shadowsOn) {
            m.castShadow = !mat.transparent;
            m.receiveShadow = !mat.transparent;
          }
          ligGroup.add(m);
        }
      }
      if (isSurfaceOnly) {
        const surfMat = createLigandSurfaceMaterial(appearance, ligSpec.color, {
          renderBackend: this.renderBackend,
        });
        const usePolarityRamp =
          (appearance?.ligandSurfaceColorMode || 'polarity') === 'polarity' &&
          ligSpec.colorMode !== 'uniform';
        const surfGeo = this._maybeClipMeshGeometry(bundle.activeLigandSurfaceGeo, {
          isSurface: true,
          appearance,
        });
        const hasAoColors = Boolean(
          surfGeo.getAttribute('color') &&
            !usePolarityRamp &&
            ligSpec.material !== 'frosted-glass'
        );
        if (hasAoColors) {
          surfMat.vertexColors = true;
        }
        const surfMesh = new THREE.Mesh(surfGeo, surfMat);
        surfMesh.name = 'LigandSurface';
        surfMesh.userData = {
          kiteComponent: 'ligand',
          kiteMeshKey: 'LigandSurface',
        };
        surfMesh.visibleToShadowRays = shadowsEnabled && !surfMat.transparent;
        if (shadowsOn) {
          surfMesh.castShadow = !surfMat.transparent;
          surfMesh.receiveShadow = !surfMat.transparent;
        }
        ligGroup.add(surfMesh);
      }
    }
    if (emitCrystalRef) {
      for (const [elem, geo] of bundle.crystalRefByElem) {
        const mat = createComponentMaterial(comp.crystalLigand, {
          element: elem,
          componentId: 'crystalLigand',
          renderBackend: this.renderBackend,
        });
        const m = new THREE.Mesh(
          this._maybeClipMeshGeometry(geo, { isSurface: false, appearance }),
          mat
        );
        m.name = `CrystalLigand_${elem}`;
        m.userData = {
          kiteComponent: 'crystalLigand',
          kiteElement: elem,
          kiteMeshKey: m.name,
        };
        m.visibleToShadowRays = shadowsEnabled && !mat.transparent;
        if (shadowsOn) {
          m.castShadow = !mat.transparent;
          m.receiveShadow = !mat.transparent;
        }
        ligGroup.add(m);
      }
    }
    if (emitHbonds) {
      const hbondMat = createComponentMaterial(comp.hbonds, {
        componentId: 'hbonds',
        renderBackend: this.renderBackend,
      });
      const m = new THREE.Mesh(
        this._maybeClipMeshGeometry(bundle.hbondGeometry, { isSurface: false, appearance }),
        hbondMat
      );
      m.name = 'HBonds';
      m.userData = {
        kiteComponent: 'hbonds',
        kiteMeshKey: m.name,
      };
      m.visibleToShadowRays = false;
      ligGroup.add(m);
    }
    return ligGroup;
  }

  async _collectComponentMeshes(bundle, appearance, requestedSet) {
    const comp = appearance.components;
    const isWebGL2 = this.renderBackend === 'webgl2';
    const shadowsEnabled = appearance?.castShadows !== false;
    const shadowsOn = Boolean(isWebGL2 && shadowsEnabled && this.renderer?.shadowMap?.enabled);
    const added = [];

    if (requestedSet.has('surface')) {
      const surfaceGeo = await this._ensureBundleSurface(bundle, appearance);
      if (surfaceGeo && (surfaceGeo.attributes?.position?.count ?? 0) > 0) {
        const mat = createComponentMaterial(comp.surface, {
          chainIndex: 0,
          componentId: 'surface',
          renderBackend: this.renderBackend,
        });
        const hasAoColors = Boolean(
          surfaceGeo.getAttribute('color') &&
            comp.surface.colorMode !== 'sasa' &&
            comp.surface.material !== 'frosted-glass'
        );
        if (hasAoColors) {
          mat.vertexColors = true;
        }
        const m = new THREE.Mesh(
          this._maybeClipMeshGeometry(surfaceGeo, { isSurface: true, appearance }),
          mat
        );
        m.name = 'ProteinSurface';
        m.userData = {
          kiteComponent: 'surface',
          kiteMeshKey: m.name,
        };
        // Solid clay & volumetric SSS surfaces cast crisp shadows; only frosted-glass / transparent veils skip shadow rays.
        m.visibleToShadowRays =
          shadowsEnabled && !mat.transparent && mat.userData?.kiteMaterialId !== 'frosted-glass';
        if (shadowsOn) {
          m.castShadow = !mat.transparent && mat.userData?.kiteMaterialId !== 'frosted-glass';
          m.receiveShadow = !mat.transparent && mat.userData?.kiteMaterialId !== 'frosted-glass';
        }
        added.push(m);
      }
    }

    const hidePresetSingleRibbon = Boolean(
      appearance?.surfaceCarve === 'preset' &&
        bundle.cfg?.hideSingleChainRibbon &&
        requestedSet.has('surface')
    );
    if (requestedSet.has('cartoon') && !hidePresetSingleRibbon) {
      let cIdx = 0;
      if (bundle.ribbonsByChain) {
        for (const [chainId, geo] of bundle.ribbonsByChain.entries()) {
          const mat = createComponentMaterial(comp.cartoon, {
            chainIndex: cIdx,
            componentId: 'cartoon',
            renderBackend: this.renderBackend,
          });
          const m = new THREE.Mesh(
            this._maybeClipMeshGeometry(geo, { isSurface: false, appearance }),
            mat
          );
          m.name = `ProteinCartoon_${chainId}`;
          m.userData = {
            kiteComponent: 'cartoon',
            kiteChain: chainId,
            kiteMeshKey: m.name,
          };
          m.visibleToShadowRays = shadowsEnabled && !mat.transparent;
          if (shadowsOn) {
            m.castShadow = !mat.transparent;
            m.receiveShadow = !mat.transparent;
          }
          added.push(m);
          cIdx += 1;
        }
      }
      if (Array.isArray(bundle.ribbonOverrides)) {
        for (const ov of bundle.ribbonOverrides) {
          const hexNoHash = String(ov.hex || '').replace(/^#/, '');
          const mat = createComponentMaterial(
            { ...comp.cartoon, colorMode: 'uniform', color: ov.hex },
            {
              chainIndex: 0,
              componentId: 'cartoon',
              renderBackend: this.renderBackend,
            }
          );
          const m = new THREE.Mesh(
            this._maybeClipMeshGeometry(ov.geo, { isSurface: false, appearance }),
            mat
          );
          m.name = `ProteinCartoonOverride_${hexNoHash}_${ov.chainId}`;
          m.userData = {
            kiteComponent: 'cartoon',
            kiteChain: ov.chainId,
            kiteOverrideHex: ov.hex,
            kiteMeshKey: m.name,
          };
          if (shadowsOn) {
            m.castShadow = !mat.transparent;
            m.receiveShadow = !mat.transparent;
          }
          added.push(m);
        }
      }
    }

    if (requestedSet.has('pocket') && bundle.pocketByElem) {
      for (const [elem, geo] of bundle.pocketByElem) {
        const isOverride = String(elem).startsWith('C_OVR_');
        const ovHex = isOverride ? `#${elem.slice(6)}` : null;
        const pocketSpec = isOverride
          ? { ...comp.pocket, colorMode: 'uniform', color: ovHex }
          : comp.pocket;
        const mat = createComponentMaterial(pocketSpec, {
          element: isOverride ? 'C' : elem,
          componentId: 'pocket',
          renderBackend: this.renderBackend,
        });
        const m = new THREE.Mesh(
          this._maybeClipMeshGeometry(geo, { isSurface: false, appearance }),
          mat
        );
        m.name = isOverride ? `PocketOverride_${elem.slice(6)}` : `Pocket_${elem}`;
        m.userData = {
          kiteComponent: 'pocket',
          kiteElement: isOverride ? 'C' : elem,
          ...(ovHex ? { kiteOverrideHex: ovHex } : {}),
          kiteMeshKey: m.name,
        };
        m.visibleToShadowRays = shadowsEnabled && !mat.transparent;
        if (shadowsOn) {
          m.castShadow = !mat.transparent;
          m.receiveShadow = !mat.transparent;
        }
        added.push(m);
      }
    }

    if (requestedSet.has('metals') && bundle.metalsByElem) {
      for (const [elem, geo] of bundle.metalsByElem) {
        const mat = createComponentMaterial(comp.metals, {
          element: elem,
          componentId: 'metals',
          renderBackend: this.renderBackend,
        });
        const m = new THREE.Mesh(
          this._maybeClipMeshGeometry(geo, { isSurface: false, appearance }),
          mat
        );
        m.name = `Metal_${elem}`;
        m.userData = {
          kiteComponent: 'metals',
          kiteElement: elem,
          kiteMeshKey: m.name,
        };
        m.visibleToShadowRays = shadowsEnabled && !mat.transparent;
        if (shadowsOn) {
          m.castShadow = !mat.transparent;
          m.receiveShadow = !mat.transparent;
        }
        added.push(m);
      }
    }

    return added;
  }

  async _applySceneState(bundle, { resetCamera = true } = {}) {
    this.complete = false;
    this.oidnComplete = false;
    this.oidnProgress = 0;
    this.latestSamples = null;
    this.renderCompletedMs = null;

    this._disposeActiveMaterials();
    const appearance = normalizeSceneAppearance(this.sceneAppearance);
    this.sceneAppearance = appearance;
    this._syncBundleResidueOverrides(bundle, appearance);
    const comp = appearance.components;
    const env = resolveStudioEnvironment(appearance);
    this.activeMatSet = env;
    const isWebGL2 = this.renderBackend === 'webgl2';

    this._applyProteinStageBounds(bundle);
    const basis = !resetCamera && this.activeBasis
      ? this.activeBasis
      : computeCameraBasis(bundle.cfg);
    this._applyLightingForBasis(basis, { syncPathTracer: false, bundle });

    if (resetCamera) {
      this._applyCameraToControls(basis, { fovDeg: appearance.viewOptics?.fovDeg ?? 36, focusToOrigin: true });
    }
    this._syncCameraProjectionParams(appearance.viewOptics, { env });
    this._syncWebglClippingPlanes(appearance.viewOptics);

    const group = new THREE.Group();
    group.name = `${bundle.complexKey}_${appearance.presetId}`;

    const requested = new Set();
    if (comp.surface?.visible) requested.add('surface');
    if (comp.cartoon?.visible) requested.add('cartoon');
    if (comp.pocket?.visible) requested.add('pocket');
    if (comp.metals?.visible) requested.add('metals');

    const builtMeshes = await this._collectComponentMeshes(bundle, appearance, requested);
    for (const m of builtMeshes) group.add(m);

    await this._ensureLigandGeometryForAppearance(bundle, appearance);
    const ligGroup = this._buildLigandGroup(bundle, appearance);
    this.activeLigandGroup = ligGroup;
    if (ligGroup.children.length > 0) {
      group.add(ligGroup);
    }

    this.activeSceneGroup = group;
    this.scene.add(group);
    this.triangles = countSceneTriangles(group);

    const snapNow = this.getCameraSnapshot();
    if (snapNow) {
      const fx = snapNow.target[0] - snapNow.position[0];
      const fy = snapNow.target[1] - snapNow.position[1];
      const fz = snapNow.target[2] - snapNow.position[2];
      const fLen = Math.hypot(fx, fy, fz) || 1;
      this._lastViewForward = [fx / fLen, fy / fLen, fz / fLen];
    }

    this.renderer.toneMapping = env.toneMapping;
    this.renderer.toneMappingExposure = env.exposure;

    if (this.triangles > 0) {
      if (isWebGL2) {
        const tRender0 = performance.now();
        this.bvhInitMs = 0;
        this._renderWebGLNow();
        this.renderStartMs = tRender0;
        this.renderCompletedMs = Math.max(1, Math.round(performance.now() - tRender0));
        this.latestSamples = null;
        this.stage = 'complete';
        this.complete = true;
      } else {
        const tBvh0 = performance.now();
        this.stage = 'building-bvh';
        this._emitUpdate();
        try {
          await this.pathTracer.setScene(this.scene, this.camera);
        } catch (err) {
          this.stage = 'error';
          this._onError?.(err);
          this._emitUpdate();
          throw err;
        }
        this.bvhInitMs = Math.round(performance.now() - tBvh0);
        this.renderStartMs = performance.now();
        this.stage = 'rendering';
      }
    } else {
      this.bvhInitMs = 0;
      this.renderStartMs = 0;
      this.stage = 'empty';
      this.renderer?.render?.(this.scene, this.camera);
    }
    this._renderStudioOverlayLabels();
    this._renderStudioFogOverlay();
    this._emitUpdate();
  }

  /**
   * Updates `viewOptics` (Projection, FOV/OrthoScale, Near/Far Slab, Depth Fog, Optical DoF,
   * Capped Slice) immediately on Camera/Fog, and debounces geometry/BVH rebuild when slice or
   * WebGPU slab changes.
   *
   * @param {object} [patchOrFull]
   * @param {{ replace?: boolean, debounceGeometryMs?: number }} [options]
   */
  setViewOptics(patchOrFull = {}, options = {}) {
    const prevVo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
    const nextRaw = options.replace ? patchOrFull : { ...prevVo, ...(patchOrFull || {}) };
    const nextVo = normalizeViewOptics(nextRaw);

    this.sceneAppearance = normalizeSceneAppearance({
      ...this.sceneAppearance,
      viewOptics: nextVo,
    });

    const sliceChanged =
      prevVo.sliceMode !== nextVo.sliceMode ||
      Math.abs(prevVo.sliceOffset - nextVo.sliceOffset) > 1e-4 ||
      Math.abs(prevVo.sliceThickness - nextVo.sliceThickness) > 1e-4 ||
      prevVo.sliceInvert !== nextVo.sliceInvert ||
      prevVo.sliceAffectAtoms !== nextVo.sliceAffectAtoms;
    const slabChanged =
      prevVo.slabEnabled !== nextVo.slabEnabled ||
      Math.abs(prevVo.slabNearOffset - nextVo.slabNearOffset) > 1e-4 ||
      Math.abs(prevVo.slabFarOffset - nextVo.slabFarOffset) > 1e-4;
    const cameraOpticsChanged =
      prevVo.projection !== nextVo.projection ||
      Math.abs(prevVo.fovDeg - nextVo.fovDeg) > 1e-4 ||
      Math.abs(prevVo.orthoScale - nextVo.orthoScale) > 1e-4 ||
      Math.abs(prevVo.focusOffset - nextVo.focusOffset) > 1e-4 ||
      prevVo.dofEnabled !== nextVo.dofEnabled ||
      Math.abs(prevVo.dofFStop - nextVo.dofFStop) > 1e-4;

    const swappedCamera = this._syncCameraProjectionParams(nextVo, { env: this.activeMatSet });
    this._syncWebglClippingPlanes(nextVo);
    this._renderStudioOverlayLabels();
    this._renderStudioFogOverlay();

    const bundle = this.cachedBundles.get(this.complexKey);
    const needsGeometryRebuild =
      Boolean(bundle && this.activeSceneGroup) &&
      (sliceChanged || (this.renderBackend === 'webgpu' && slabChanged));

    if (needsGeometryRebuild) {
      const waitMs = Number.isFinite(Number(options.debounceGeometryMs))
        ? Math.max(0, Number(options.debounceGeometryMs))
        : 90;
      if (this._sliceRebuildTimer) {
        clearTimeout(this._sliceRebuildTimer);
        this._sliceRebuildTimer = null;
      }
      const trigger = () =>
        this._enqueueSceneOp(async () => {
          const b = this.cachedBundles.get(this.complexKey);
          if (b && !this._disposed) {
            await this._applySceneState(b, { resetCamera: false });
          }
        });
      if (waitMs <= 0) {
        return trigger().then(() => ({ ...nextVo }));
      }
      this._sliceRebuildTimer = setTimeout(() => {
        this._sliceRebuildTimer = null;
        if (!this._disposed) void trigger();
      }, waitMs);
      return Promise.resolve({ ...nextVo });
    }

    if ((cameraOpticsChanged || slabChanged) && this.triangles > 0 && !this._sceneBusy && !this._disposed) {
      this._cameraEpoch += 1;
      if (this.renderBackend === 'webgl2') {
        this._renderWebGLNow();
      } else if (this.pathTracer?.scene) {
        if (swappedCamera) {
          this.pathTracer.setCamera(this.camera);
        } else {
          this.pathTracer.updateCamera();
        }
        this.complete = false;
        this.oidnComplete = false;
        this.renderCompletedMs = null;
        this.renderStartMs = performance.now();
        this._ptRenderEpoch = this._cameraEpoch;
        this._emitUpdate();
      }
    }
    return Promise.resolve({ ...nextVo });
  }

  getViewOptics() {
    return normalizeViewOptics(this.sceneAppearance?.viewOptics);
  }

  _resetFogWebGLState() {
    if (this._fogGlState?.vaoMap) {
      this._fogGlState.vaoMap.clear();
    }
    this._fogGlState = null;
  }

  _disposeFogWebGL() {
    const gl = this._fogGl;
    const state = this._fogGlState;
    if (gl && state && !gl.isContextLost?.()) {
      for (const entry of state.vaoMap.values()) {
        if (entry.vao) gl.deleteVertexArray(entry.vao);
        if (entry.posBuf) gl.deleteBuffer(entry.posBuf);
        if (entry.idxBuf) gl.deleteBuffer(entry.idxBuf);
      }
      state.vaoMap.clear();
      if (state.program) gl.deleteProgram(state.program);
    } else if (state?.vaoMap) {
      state.vaoMap.clear();
    }
    this._fogGlState = null;
    this._fogGl = null;
  }

  _ensureFogWebGL() {
    const canvas = this._fogOverlayCanvas;
    if (!canvas || this._fogGlUnavailable || this._disposed) return null;
    if (!this._fogGl) {
      const gl = canvas.getContext?.('webgl2', {
        alpha: true,
        premultipliedAlpha: true,
        antialias: true,
        depth: true,
        stencil: false,
        preserveDrawingBuffer: true,
      }) || null;
      if (!gl) {
        this._fogGlUnavailable = true;
        return null;
      }
      this._fogGl = gl;
    }
    const gl = this._fogGl;
    if (gl.isContextLost?.()) {
      this._resetFogWebGLState();
      return null;
    }
    if (!this._fogGlState) {
      try {
        const program = compileFogShaderProgram(gl, STUDIO_FOG_VS, STUDIO_FOG_FS);
        const u = (name) => gl.getUniformLocation(program, name);
        this._fogGlState = {
          program,
          vaoMap: new Map(),
          frameCounter: 0,
          clipPlaneData: new Float32Array(16),
          uniforms: {
            uModelMatrix: u('uModelMatrix'),
            uViewMatrix: u('uViewMatrix'),
            uProjMatrix: u('uProjMatrix'),
            uCamPos: u('uCamPos'),
            uCamFwd: u('uCamFwd'),
            uFocusDepth: u('uFocusDepth'),
            uClearHalfWidth: u('uClearHalfWidth'),
            uNearDepth: u('uNearDepth'),
            uFarDepth: u('uFarDepth'),
            uFrontIntensity: u('uFrontIntensity'),
            uBackIntensity: u('uBackIntensity'),
            uSlabEnabled: u('uSlabEnabled'),
            uSlabNear: u('uSlabNear'),
            uSlabFar: u('uSlabFar'),
            uApplyAtomSlice: u('uApplyAtomSlice'),
            uClipPlaneCount: u('uClipPlaneCount'),
            uClipPlanes: u('uClipPlanes[0]') ?? u('uClipPlanes'),
            uHasInvertedSlab: u('uHasInvertedSlab'),
            uInvSlabNeg: u('uInvSlabNeg'),
            uInvSlabPos: u('uInvSlabPos'),
            uSphereMode: u('uSphereMode'),
            uSphere: u('uSphere'),
            uFogColor: u('uFogColor'),
            uMeshOpacity: u('uMeshOpacity'),
          },
        };
      } catch (err) {
        console.warn('[StudioEngine] WebGL2 fog shader init failed:', err);
        this._fogGlUnavailable = true;
        return null;
      }
    }
    return { gl, state: this._fogGlState };
  }

  _getOrCreateFogVao(gl, state, geometry) {
    const posAttr = geometry?.attributes?.position;
    if (!posAttr || posAttr.count <= 0) return null;
    const indexAttr = geometry.index || null;
    const key = geometry.uuid || geometry;
    const posVer = posAttr.version ?? 0;
    const idxVer = indexAttr ? (indexAttr.version ?? 0) : -1;
    let entry = state.vaoMap.get(key);
    const needsUpload =
      !entry ||
      entry.posVersion !== posVer ||
      entry.idxVersion !== idxVer ||
      entry.posCount !== posAttr.count ||
      entry.idxCount !== (indexAttr ? indexAttr.count : 0);

    if (needsUpload) {
      if (!entry) {
        entry = {
          vao: gl.createVertexArray(),
          posBuf: gl.createBuffer(),
          idxBuf: null,
        };
        state.vaoMap.set(key, entry);
      }
      gl.bindVertexArray(entry.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, entry.posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, extractFogPositionsArray(posAttr), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      if (indexAttr && indexAttr.count > 0) {
        if (!entry.idxBuf) entry.idxBuf = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, entry.idxBuf);
        const rawIdx = indexAttr.array;
        if (rawIdx instanceof Uint16Array) {
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, rawIdx, gl.STATIC_DRAW);
          entry.idxType = gl.UNSIGNED_SHORT;
        } else {
          const idxArr = rawIdx instanceof Uint32Array ? rawIdx : Uint32Array.from(rawIdx);
          gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxArr, gl.STATIC_DRAW);
          entry.idxType = gl.UNSIGNED_INT;
        }
        entry.indexed = true;
        entry.drawCount = indexAttr.count;
      } else {
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
        if (entry.idxBuf) {
          gl.deleteBuffer(entry.idxBuf);
          entry.idxBuf = null;
        }
        entry.indexed = false;
        entry.drawCount = posAttr.count;
      }
      gl.bindVertexArray(null);
      entry.posVersion = posVer;
      entry.idxVersion = idxVer;
      entry.posCount = posAttr.count;
      entry.idxCount = indexAttr ? indexAttr.count : 0;
    }

    entry.lastFrame = state.frameCounter;
    return entry;
  }

  _renderStudioFogOverlay() {
    const canvas = this._fogOverlayCanvas;
    if (!canvas || this._disposed) return;
    const vo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
    const hasFog = vo.fogEnabled && (vo.fogFrontIntensity > 0.005 || vo.fogBackIntensity > 0.005);
    const hasScene = Boolean(this.activeSceneGroup && this.triangles > 0 && this.camera && this.controls);

    if (!hasFog || !hasScene) {
      canvas.style.opacity = '0';
      if (this._fogGl && !this._fogGl.isContextLost?.() && canvas.width > 0 && canvas.height > 0) {
        this._fogGl.viewport(0, 0, canvas.width, canvas.height);
        this._fogGl.clearColor(0, 0, 0, 0);
        this._fogGl.clearDepth(1.0);
        this._fogGl.clear(this._fogGl.COLOR_BUFFER_BIT | this._fogGl.DEPTH_BUFFER_BIT);
      }
      return;
    }

    const fogCtx = this._ensureFogWebGL();
    if (!fogCtx) {
      canvas.style.opacity = '0';
      return;
    }
    const { gl, state } = fogCtx;
    const dpr = typeof window !== 'undefined' && Number.isFinite(window.devicePixelRatio) ? window.devicePixelRatio : 1;
    const fallbackW = Math.round((this.canvas?.clientWidth || this._logicalWidth || canvas.clientWidth || 640) * dpr);
    const fallbackH = Math.round((this.canvas?.clientHeight || this._logicalHeight || canvas.clientHeight || 400) * dpr);
    const targetW = Math.max(1, Math.min(4096, this.canvas?.width || fallbackW));
    const targetH = Math.max(1, Math.min(4096, this.canvas?.height || fallbackH));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    this.scene?.updateMatrixWorld(true);
    this.camera.updateMatrixWorld(true);

    const camPos = this.camera.position;
    const camTgt = this.controls.target;
    const fwd = new THREE.Vector3().subVectors(camTgt, camPos);
    const camDist = fwd.length() || 42;
    fwd.divideScalar(camDist);

    const nearOff = Math.min(vo.slabNearOffset, vo.slabFarOffset - 0.5);
    const farOff = Math.max(vo.slabFarOffset, nearOff + 0.5);
    const slabNear = Math.max(0.2, camDist + nearOff);
    const slabFar = Math.max(slabNear + 0.5, camDist + farOff);
    const nearDepth = vo.slabEnabled ? slabNear : Math.max(0.2, camDist + vo.focusOffset - vo.fogClearHalfWidth - 28.0);
    const farDepth = vo.slabEnabled ? slabFar : camDist + vo.focusOffset + vo.fogClearHalfWidth + 32.0;
    const focusDepth = Math.max(0.5, camDist + vo.focusOffset);

    const bgHex = Number.isFinite(this.activeMatSet?.bgColor) ? (this.activeMatSet.bgColor >>> 0) : 0xffffff;
    const fogR = ((bgHex >> 16) & 255) / 255;
    const fogG = ((bgHex >> 8) & 255) / 255;
    const fogB = (bgHex & 255) / 255;

    const projMat = computeWebGLFogProjectionMatrix(this.camera, this._fogProjMat);
    const viewMat = this.camera.matrixWorldInverse;

    const opaqueMeshes = [];
    const translucentMeshes = [];
    this.activeSceneGroup.traverse((obj) => {
      if (!obj?.isMesh || !obj.visible) return;
      const posAttr = obj.geometry?.attributes?.position;
      if (!posAttr || posAttr.count <= 0) return;
      const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
      const matId = mat?.userData?.kiteMaterialId;
      const matOpacity = Number.isFinite(mat?.opacity) ? Math.min(1, Math.max(0, mat.opacity)) : 1.0;
      const isSurfaceMesh =
        obj.userData?.kiteComponent === 'surface' ||
        obj.name === 'ProteinSurface' ||
        obj.name === 'LigandSurface';
      const isTranslucent =
        matOpacity < 0.85 || matId === 'frosted-glass' || matId === 'ligand-surface';
      const item = { mesh: obj, opacity: matOpacity, isSurfaceMesh };
      if (isTranslucent) translucentMeshes.push(item);
      else opaqueMeshes.push(item);
    });

    if (opaqueMeshes.length === 0 && translucentMeshes.length === 0) {
      canvas.style.opacity = '0';
      return;
    }

    const sliceClipSpec =
      this.renderBackend === 'webgl2' && vo.sliceMode !== 'none' && vo.sliceAffectAtoms
        ? buildStudioClipPlanes(vo, this.getCameraSnapshot(), {
            includeSlab: false,
            includeSlice: true,
            sliceCenter: this._getActiveSliceCenter(),
          })
        : null;

    state.frameCounter += 1;
    const u = state.uniforms;
    gl.viewport(0, 0, targetW, targetH);
    gl.clearColor(0, 0, 0, 0);
    gl.clearDepth(1.0);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.useProgram(state.program);
    gl.uniformMatrix4fv(u.uViewMatrix, false, viewMat.elements);
    gl.uniformMatrix4fv(u.uProjMatrix, false, projMat.elements);
    gl.uniform3f(u.uCamPos, camPos.x, camPos.y, camPos.z);
    gl.uniform3f(u.uCamFwd, fwd.x, fwd.y, fwd.z);
    gl.uniform1f(u.uFocusDepth, focusDepth);
    gl.uniform1f(u.uClearHalfWidth, vo.fogClearHalfWidth);
    gl.uniform1f(u.uNearDepth, nearDepth);
    gl.uniform1f(u.uFarDepth, farDepth);
    gl.uniform1f(u.uFrontIntensity, vo.fogFrontIntensity);
    gl.uniform1f(u.uBackIntensity, vo.fogBackIntensity);
    gl.uniform1i(u.uSlabEnabled, vo.slabEnabled ? 1 : 0);
    gl.uniform1f(u.uSlabNear, slabNear);
    gl.uniform1f(u.uSlabFar, slabFar);
    gl.uniform3f(u.uFogColor, fogR, fogG, fogB);

    if (sliceClipSpec && sliceClipSpec.isActive) {
      const planes = sliceClipSpec.planes || [];
      const count = Math.min(4, planes.length);
      state.clipPlaneData.fill(0);
      for (let i = 0; i < count; i++) {
        state.clipPlaneData[i * 4] = planes[i].normal.x;
        state.clipPlaneData[i * 4 + 1] = planes[i].normal.y;
        state.clipPlaneData[i * 4 + 2] = planes[i].normal.z;
        state.clipPlaneData[i * 4 + 3] = planes[i].constant;
      }
      gl.uniform1i(u.uClipPlaneCount, count);
      if (u.uClipPlanes) gl.uniform4fv(u.uClipPlanes, state.clipPlaneData);
      if (sliceClipSpec.invertedSlab) {
        const { negPlane, posPlane } = sliceClipSpec.invertedSlab;
        gl.uniform1i(u.uHasInvertedSlab, 1);
        gl.uniform4f(u.uInvSlabNeg, negPlane.normal.x, negPlane.normal.y, negPlane.normal.z, negPlane.constant);
        gl.uniform4f(u.uInvSlabPos, posPlane.normal.x, posPlane.normal.y, posPlane.normal.z, posPlane.constant);
      } else {
        gl.uniform1i(u.uHasInvertedSlab, 0);
      }
      if (sliceClipSpec.sphere) {
        const sp = sliceClipSpec.sphere;
        gl.uniform1i(u.uSphereMode, sp.invert ? 2 : 1);
        gl.uniform4f(u.uSphere, sp.center[0], sp.center[1], sp.center[2], sp.radius);
      } else {
        gl.uniform1i(u.uSphereMode, 0);
      }
    } else {
      gl.uniform1i(u.uClipPlaneCount, 0);
      gl.uniform1i(u.uHasInvertedSlab, 0);
      gl.uniform1i(u.uSphereMode, 0);
    }

    const drawBatch = (batch, useOpacity) => {
      for (const item of batch) {
        const entry = this._getOrCreateFogVao(gl, state, item.mesh.geometry);
        if (!entry || entry.drawCount <= 0) continue;
        const applyAtomSlice = Boolean(sliceClipSpec?.isActive && !item.isSurfaceMesh);
        gl.uniform1i(u.uApplyAtomSlice, applyAtomSlice ? 1 : 0);
        gl.uniform1f(u.uMeshOpacity, useOpacity ? Math.max(0.05, Math.min(1, item.opacity)) : 1.0);
        gl.uniformMatrix4fv(u.uModelMatrix, false, item.mesh.matrixWorld.elements);
        gl.bindVertexArray(entry.vao);
        if (entry.indexed) {
          gl.drawElements(gl.TRIANGLES, entry.drawCount, entry.idxType, 0);
        } else {
          gl.drawArrays(gl.TRIANGLES, 0, entry.drawCount);
        }
      }
    };

    if (opaqueMeshes.length > 0) {
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      drawBatch(opaqueMeshes, false);
    }
    if (translucentMeshes.length > 0) {
      gl.depthMask(false);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      drawBatch(translucentMeshes, true);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    gl.bindVertexArray(null);

    const expireBefore = state.frameCounter - 4;
    for (const [key, entry] of state.vaoMap.entries()) {
      if (entry.lastFrame < expireBefore) {
        if (entry.vao) gl.deleteVertexArray(entry.vao);
        if (entry.posBuf) gl.deleteBuffer(entry.posBuf);
        if (entry.idxBuf) gl.deleteBuffer(entry.idxBuf);
        state.vaoMap.delete(key);
      }
    }
    canvas.style.opacity = '1';
  }

  getSideViewDepthProfile() {
    const vo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
    const snap = this.getCameraSnapshot() || { position: [0, 0, 42], target: [0, 0, 0], up: [0, 1, 0] };
    const tgt = snap.target;
    const fx = tgt[0] - snap.position[0];
    const fy = tgt[1] - snap.position[1];
    const fz = tgt[2] - snap.position[2];
    const camDist = Math.hypot(fx, fy, fz) || 42;
    const fwd = [fx / camDist, fy / camDist, fz / camDist];
    const up = snap.up || [0, 1, 0];

    const points = [];
    const bundle = this.cachedBundles.get(this.complexKey);
    if (bundle) {
      const ligAtoms = bundle.activePoseAtoms?.length ? bundle.activePoseAtoms : bundle.parsed?.ligandAtoms;
      const ligCount = ligAtoms?.length || 0;
      const ligStride = Math.max(1, Math.ceil(ligCount / 90));
      for (let i = 0; i < ligCount; i += ligStride) {
        const a = ligAtoms[i];
        const dx = a.x - tgt[0];
        const dy = a.y - tgt[1];
        const dz = a.z - tgt[2];
        points.push([
          Math.round((dx * fwd[0] + dy * fwd[1] + dz * fwd[2]) * 100) / 100,
          Math.round((dx * up[0] + dy * up[1] + dz * up[2]) * 100) / 100,
          1,
        ]);
      }
      const fc = bundle.fogCoords;
      if (fc && fc.length >= 3) {
        const recCount = Math.floor(fc.length / 3);
        const stride = Math.max(1, Math.ceil(recCount / 260));
        for (let i = 0; i < recCount; i += stride) {
          const idx = i * 3;
          const dx = fc[idx] - tgt[0];
          const dy = fc[idx + 1] - tgt[1];
          const dz = fc[idx + 2] - tgt[2];
          points.push([
            Math.round((dx * fwd[0] + dy * fwd[1] + dz * fwd[2]) * 100) / 100,
            Math.round((dx * up[0] + dy * up[1] + dz * up[2]) * 100) / 100,
            0,
          ]);
        }
      }
    }

    return {
      camDist: Math.round(camDist * 100) / 100,
      nearOffset: vo.slabNearOffset,
      farOffset: vo.slabFarOffset,
      focusOffset: vo.focusOffset,
      clearHalfWidth: vo.fogClearHalfWidth,
      fovDeg: vo.fovDeg,
      projection: vo.projection,
      orthoScale: vo.orthoScale,
      points,
    };
  }

  computeAutoPocketSlab(padding = 9.0) {
    const pad = Math.max(2, Math.min(40, Number(padding) || 9.0));
    const snap = this.getCameraSnapshot() || { position: [0, 0, 42], target: [0, 0, 0] };
    const tgt = snap.target;
    const fx = tgt[0] - snap.position[0];
    const fy = tgt[1] - snap.position[1];
    const fz = tgt[2] - snap.position[2];
    const camDist = Math.hypot(fx, fy, fz) || 42;
    const fwd = [fx / camDist, fy / camDist, fz / camDist];

    const bundle = this.cachedBundles.get(this.complexKey);
    let minRelZ = Infinity;
    let maxRelZ = -Infinity;
    if (bundle) {
      const ligAtoms = bundle.activePoseAtoms?.length ? bundle.activePoseAtoms : bundle.parsed?.ligandAtoms;
      if (ligAtoms?.length) {
        for (const a of ligAtoms) {
          const z = (a.x - tgt[0]) * fwd[0] + (a.y - tgt[1]) * fwd[1] + (a.z - tgt[2]) * fwd[2];
          if (z < minRelZ) minRelZ = z;
          if (z > maxRelZ) maxRelZ = z;
        }
      }
      const fc = bundle.fogCoords;
      if (fc?.length >= 3) {
        for (let i = 0; i < fc.length; i += 3) {
          if (fc[i] * fc[i] + fc[i + 1] * fc[i + 1] + fc[i + 2] * fc[i + 2] <= 36.0) {
            const z = (fc[i] - tgt[0]) * fwd[0] + (fc[i + 1] - tgt[1]) * fwd[1] + (fc[i + 2] - tgt[2]) * fwd[2];
            if (z < minRelZ) minRelZ = z;
            if (z > maxRelZ) maxRelZ = z;
          }
        }
      }
    }

    if (!Number.isFinite(minRelZ) || !Number.isFinite(maxRelZ)) {
      minRelZ = -4.0;
      maxRelZ = 4.0;
    }

    const slabNearOffset = Math.max(-180, Math.min(175, Math.round((minRelZ - pad) * 10) / 10));
    const slabFarOffset = Math.max(slabNearOffset + 2.0, Math.min(180, Math.round((maxRelZ + pad) * 10) / 10));
    const focusOffset = Math.max(-120, Math.min(120, Math.round(0.5 * (minRelZ + maxRelZ) * 10) / 10));
    const fogClearHalfWidth = Math.max(4, Math.min(24, Math.round(((maxRelZ - minRelZ) * 0.5 + pad * 0.45) * 10) / 10));
    return {
      slabEnabled: true,
      slabNearOffset,
      slabFarOffset,
      focusOffset,
      fogClearHalfWidth,
    };
  }

  async _applyLigandPoseInternal(coordsInput, scoreKcal, poseMeta = {}) {
    const bundle = this.cachedBundles.get(this.complexKey);
    if (!bundle || !this.activeSceneGroup || this._disposed) return false;
    if (!coordsInput || coordsInput.length < 3) return false;

    const coordsFloat32Array =
      coordsInput instanceof Float32Array ? coordsInput : Float32Array.from(coordsInput);

    const t0 = performance.now();
    const refCenter = bundle.parsed.originalCentroid || bundle.parsed.center;
    const baseTopology =
      poseMeta.ligandTopology?.atoms?.length
        ? poseMeta.ligandTopology.atoms.map((a, idx) => ({
            rec: 'HETATM',
            name: a.name || a.atom_name || `${a.elem || 'C'}${idx + 1}`,
            resName: a.resName || a.res_name || 'LIG',
            chain: a.chain || 'L',
            resSeq: Number(a.resSeq ?? a.res_seq ?? 1),
            x: 0,
            y: 0,
            z: 0,
            elem: String(a.elem || 'C').trim().toUpperCase() || 'C',
          }))
        : bundle.parsed.ligandAtoms;

    const updatedLigandAtoms = mapLigandPoseCoords(
      baseTopology,
      coordsFloat32Array,
      refCenter
    );
    if (updatedLigandAtoms.length === 0) return false;

    const prevLigandByElem = bundle.activeLigandByElem;
    const prevHBondGeo = bundle.hbondGeometry;
    const prevLigGroup = this.activeLigandGroup;
    let prevPocketByElem = null;

    const ro = normalizeResidueOverrides(this.sceneAppearance?.residueOverrides);
    const pocketRadius = Number(this.sceneAppearance?.pocketRadius ?? bundle.pocketRadius ?? 5.0);
    const hiddenSet = new Set(ro.hidden);
    const visibleProtAtoms = hiddenSet.size > 0
      ? bundle.parsed.proteinAtoms.filter((a) => {
          const rk = normalizeResidueKey(`${a.chain}:${a.resSeq}`);
          return !rk || !hiddenSet.has(rk);
        })
      : bundle.parsed.proteinAtoms;

    let pocketResidueKeys = null;
    if (ro.sticks.length > 0 || ro.hiddenSticks.length > 0 || hiddenSet.size > 0) {
      const baseAuto = extractPocketAndHBonds(visibleProtAtoms, updatedLigandAtoms, pocketRadius, {
        includePocketAtoms: true,
        maxPocketResidues: Infinity,
        hbondCutoff: 3.5,
        maxHbonds: 16,
      });
      const keys = new Set();
      for (const a of baseAuto.pocketAtoms) {
        const rk = normalizeResidueKey(`${a.chain}:${a.resSeq}`);
        if (rk) keys.add(rk);
      }
      for (const k of ro.hiddenSticks) keys.delete(k);
      for (const k of ro.sticks) {
        if (!hiddenSet.has(k)) keys.add(k);
      }
      pocketResidueKeys = keys;
    }

    const { pocketAtoms, hbondGeometry, hbondCount, pocketResidueCount } = extractPocketAndHBonds(
      visibleProtAtoms,
      updatedLigandAtoms,
      pocketRadius,
      {
        includePocketAtoms: true,
        maxPocketResidues: Infinity,
        pocketResidueKeys,
        hbondCutoff: 3.5,
        maxHbonds: 16,
      }
    );
    const nextPocketKeySig = this._computePocketAtomKeySig(pocketAtoms);
    const pocketChanged = nextPocketKeySig !== (bundle.activePocketKeySig || '');
    if (pocketChanged) {
      prevPocketByElem = bundle.pocketByElem;
      bundle.pocketByElem = buildBallAndStickByElement(pocketAtoms, {
        atomScale: 0.175,
        bondRadius: 0.105,
        sameResidueOnly: true,
        colorOverrideMap: ro.colors,
      });
      bundle.pocketRadius = pocketRadius;
      bundle.pocketResidueCount = pocketResidueCount;
      bundle.activePocketKeySig = nextPocketKeySig;
    }
    const cartoonQuality = this.sceneAppearance?.cartoonQuality || 'high';
    const cartoonSmoothness = Number.isFinite(Number(this.sceneAppearance?.cartoonSmoothness))
      ? Math.max(0, Math.min(10, Math.round(Number(this.sceneAppearance.cartoonSmoothness))))
      : 5;
    bundle.builtOverridesSig = JSON.stringify({
      ro,
      pocketRadius,
      posePocketSig: this._computePosePocketSig(updatedLigandAtoms),
      cartoonQuality,
      cartoonSmoothness,
    });
    bundle.hbondFromPose = true;
    const targetLigStyle = this.sceneAppearance?.ligandStyle || 'ball-and-stick';
    const ligandByElem = buildLigandGeometryByElement(updatedLigandAtoms, {
      style: targetLigStyle,
      isCrystalRef: false,
    });

    bundle.activePoseAtoms = updatedLigandAtoms;
    bundle.activeLigandByElem = ligandByElem;
    bundle.builtLigandStyle = targetLigStyle;
    bundle.hbondGeometry = hbondGeometry;
    bundle.hbondCount = hbondCount;
    const hasCrystalRef = Boolean(
      (poseMeta.isRedock || poseMeta.showCrystalReference) &&
        !poseMeta.ligandTopology?.atoms?.length &&
        bundle.parsed.ligandAtoms?.length > 0
    );
    bundle.hasCrystalReference = hasCrystalRef;
    bundle.showCrystalReference =
      hasCrystalRef &&
      (poseMeta.showCrystalReference !== undefined
        ? Boolean(poseMeta.showCrystalReference)
        : Boolean(this.sceneAppearance?.components?.crystalLigand?.visible ?? true));
    this._activeCenteredLigandCoords = Array.from(coordsFloat32Array);
    this._activeLigandId = poseMeta.ligandId ?? null;
    this._activeHasExternalTopology = Boolean(poseMeta.ligandTopology?.atoms?.length);
    this.poseInfo = {
      runId: poseMeta.runId ?? 0,
      poseId: poseMeta.poseId ?? 0,
      scoreKcal,
      atomCount: updatedLigandAtoms.length,
      hbondCount,
      poseUpdateMs: 0,
      checksumOk: poseMeta.checksumOk ?? true,
      staticPose: Boolean(poseMeta.staticPose),
    };
    await this._ensureLigandGeometryForAppearance(bundle, this.sceneAppearance);

    if (prevLigGroup) {
      this.activeSceneGroup.remove(prevLigGroup);
      prevLigGroup.traverse((o) => {
        if (o.isMesh && o.material) {
          o.material.dispose();
        }
      });
    }

    if (pocketChanged && this.activeSceneGroup) {
      const stalePocketMeshes = this.activeSceneGroup.children.filter(
        (c) => c?.userData?.kiteComponent === 'pocket'
      );
      for (const oldMesh of stalePocketMeshes) {
        this.activeSceneGroup.remove(oldMesh);
        if (oldMesh.material) {
          if (Array.isArray(oldMesh.material)) {
            oldMesh.material.forEach((m) => m.dispose());
          } else {
            oldMesh.material.dispose();
          }
        }
      }
      if (this.sceneAppearance?.components?.pocket?.visible) {
        const nextPocketMeshes = await this._collectComponentMeshes(
          bundle,
          this.sceneAppearance,
          new Set(['pocket'])
        );
        for (const pm of nextPocketMeshes) {
          this.activeSceneGroup.add(pm);
        }
      }
    }

    if (
      this.activeSceneGroup &&
      this.sceneAppearance?.components?.surface?.visible &&
      this._resolveActiveSliceSpec(this.sceneAppearance)
    ) {
      const staleSurfaceMeshes = this.activeSceneGroup.children.filter(
        (c) => c?.userData?.kiteComponent === 'surface'
      );
      for (const oldMesh of staleSurfaceMeshes) {
        this.activeSceneGroup.remove(oldMesh);
        if (oldMesh.material) {
          if (Array.isArray(oldMesh.material)) {
            oldMesh.material.forEach((m) => m.dispose());
          } else {
            oldMesh.material.dispose();
          }
        }
      }
      const nextSurfaceMeshes = await this._collectComponentMeshes(
        bundle,
        this.sceneAppearance,
        new Set(['surface'])
      );
      for (const sm of nextSurfaceMeshes) {
        this.activeSceneGroup.add(sm);
      }
    }

    const nextLigGroup = this._buildLigandGroup(bundle, this.sceneAppearance);
    this.activeLigandGroup = nextLigGroup;
    if (nextLigGroup.children.length > 0) {
      this.activeSceneGroup.add(nextLigGroup);
    }
    this.triangles = countSceneTriangles(this.activeSceneGroup);

    this.complete = false;
    this.oidnComplete = false;
    this.oidnProgress = 0;
    this.latestSamples = null;
    this.renderCompletedMs = null;

    try {
      if (this.triangles > 0) {
        if (this.renderBackend === 'webgl2') {
          this._renderWebGLNow();
        } else {
          await this.pathTracer.setScene(this.scene, this.camera);
        }
      }
    } finally {
      disposeGeometryMap(prevLigandByElem);
      if (prevPocketByElem) {
        disposeGeometryMap(prevPocketByElem);
      }
      if (prevHBondGeo) {
        if (prevHBondGeo.boundsTree) prevHBondGeo.boundsTree = null;
        prevHBondGeo.dispose();
      }
    }

    const updateMs = Math.round(performance.now() - t0);
    this.renderStartMs = performance.now();
    if (this.triangles === 0) {
      this.renderStartMs = 0;
      this.stage = 'empty';
      this.renderer?.render?.(this.scene, this.camera);
    } else if (this.renderBackend === 'webgl2') {
      this.stage = 'complete';
      this.complete = true;
      this.renderCompletedMs = Math.max(1, updateMs);
    } else {
      this.stage = 'rendering';
    }
    this.poseInfo = {
      runId: poseMeta.runId ?? 0,
      poseId: poseMeta.poseId ?? 0,
      scoreKcal,
      atomCount: updatedLigandAtoms.length,
      hbondCount,
      poseUpdateMs: updateMs,
      checksumOk: poseMeta.checksumOk ?? true,
      staticPose: Boolean(poseMeta.staticPose),
    };
    this._renderStudioOverlayLabels();
    this._renderStudioFogOverlay();
    this._emitUpdate();
    return true;
  }

  /**
   * Update only the lightweight ligand ball-and-stick + H-bonds mesh while keeping
   * cached protein surface, ribbons, and pocket BVHs intact! Serialized via `_sceneBusy`
   * + latest-wins coalescing so rapid 30 Hz pose streams never overlap `setScene`.
   */
  updateLigandPose(coordsFloat32Array, scoreKcal, poseMeta = {}) {
    this._pendingPose = { coords: coordsFloat32Array, scoreKcal, poseMeta };
    if (this._poseDrainPromise) {
      return this._poseDrainPromise;
    }
    const drain = this._enqueueSceneOp(async () => {
      let lastResult = false;
      while (this._pendingPose && !this._disposed) {
        const next = this._pendingPose;
        this._pendingPose = null;
        lastResult = await this._applyLigandPoseInternal(
          next.coords,
          next.scoreKcal,
          next.poseMeta
        );
        if (this._pendingPose) {
          this._sceneBusy = false;
          try {
            await this._waitForCompilerIdle();
          } finally {
            this._sceneBusy = true;
          }
        }
      }
      return lastResult;
    }).finally(() => {
      if (this._poseDrainPromise === drain) {
        this._poseDrainPromise = null;
      }
    });
    this._poseDrainPromise = drain;
    return drain;
  }

  /**
   * Cleanly render a single clicked docking pose through the serialized scene queue,
   * disposing prior ligand/H-bond geometries and resetting path-tracer accumulation
   * with zero WGSL `bvh_GeometryStruct` validation errors.
   */
  setLigandPoseStatic(coordsFloat32Array, scoreKcal = null, meta = {}) {
    this._pendingPose = null;
    return this._enqueueSceneOp(async () =>
      this._applyLigandPoseInternal(coordsFloat32Array, scoreKcal, {
        ...meta,
        staticPose: true,
      })
    );
  }

  async setShowCrystalReference(visible) {
    return this._enqueueSceneOp(async () => {
      const nextVis = Boolean(visible);
      this.sceneAppearance = normalizeSceneAppearance({
        ...this.sceneAppearance,
        components: {
          ...this.sceneAppearance.components,
          crystalLigand: {
            ...this.sceneAppearance.components?.crystalLigand,
            visible: nextVis,
          },
        },
      });
      const bundle = this.cachedBundles.get(this.complexKey);
      if (!bundle || !this.activeSceneGroup || this._disposed) return false;
      const canShowRef = Boolean(
        (bundle.hasCrystalReference ||
          (bundle.activeLigandByElem && !this._activeLigandId && !this._activeHasExternalTopology)) &&
          bundle.parsed.ligandAtoms?.length > 0
      );
      bundle.hasCrystalReference = canShowRef;
      const nextShow = nextVis && canShowRef;
      const hasMeshNow = Boolean(
        this.activeLigandGroup?.children?.some((c) => c.userData?.kiteComponent === 'crystalLigand')
      );
      if (Boolean(bundle.showCrystalReference) === nextShow && hasMeshNow === nextShow) return true;
      bundle.showCrystalReference = nextShow;
      if (nextShow) {
        await this._ensureLigandGeometryForAppearance(bundle, this.sceneAppearance);
      }
      const prevLigGroup = this.activeLigandGroup;
      if (prevLigGroup) {
        this.activeSceneGroup.remove(prevLigGroup);
        prevLigGroup.traverse((o) => {
          if (o.isMesh && o.material) {
            o.material.dispose();
          }
        });
      }
      const nextLigGroup = this._buildLigandGroup(bundle, this.sceneAppearance);
      this.activeLigandGroup = nextLigGroup;
      if (nextLigGroup.children.length > 0) {
        this.activeSceneGroup.add(nextLigGroup);
      }
      this.triangles = countSceneTriangles(this.activeSceneGroup);
      this.complete = false;
      this.oidnComplete = false;
      this.oidnProgress = 0;
      this.latestSamples = null;
      this.renderCompletedMs = null;
      if (this.triangles > 0) {
        if (this.renderBackend === 'webgl2') {
          this._renderWebGLNow();
        } else {
          await this.pathTracer.setScene(this.scene, this.camera);
        }
      }
      this._emitUpdate();
      return true;
    });
  }

  resize(width, height) {
    if (!this.renderer || !this.camera || (this.renderBackend === 'webgpu' && !this.pathTracer) || this._disposed) {
      return;
    }
    if (this._fixedSize) return;
    const w = Math.max(320, Math.round(width));
    const h = Math.max(240, Math.round(height));
    if (this._logicalWidth === w && this._logicalHeight === h) {
      return;
    }
    this._logicalWidth = w;
    this._logicalHeight = h;
    const vo = normalizeViewOptics(this.sceneAppearance?.viewOptics);
    const aspect = w / h;
    if (this._perspCamera) {
      this._perspCamera.aspect = aspect;
      this._perspCamera.updateProjectionMatrix();
    }
    if (this._orthoCamera) {
      const halfH = Math.max(2, vo.orthoScale * 0.5);
      this._orthoCamera.top = halfH;
      this._orthoCamera.bottom = -halfH;
      this._orthoCamera.left = -halfH * aspect;
      this._orthoCamera.right = halfH * aspect;
      this._orthoCamera.updateProjectionMatrix();
    }
    this.renderer.setSize(w, h, false);
    this.controls?.handleResize?.();
    if (this.renderBackend === 'webgl2') {
      this._renderWebGLNow();
    } else if (this.triangles > 0 && !this._sceneBusy && this.pathTracer.scene && this.pathTracer._cameraRayFnHandle) {
      this._ptRenderEpoch = this._cameraEpoch;
      this.pathTracer.updateCamera();
    }
    this._renderStudioOverlayLabels();
    this._renderStudioFogOverlay();
  }

  exportPngDataUrl() {
    if (!this.canvas) return null;
    if (this.renderBackend === 'webgl2') {
      this._renderWebGLNow();
    } else if (this.renderBackend === 'webgpu' && this.pathTracer?.scene && this.triangles > 0) {
      this.pathTracer.renderTo(null);
    }
    this._renderStudioFogOverlay();
    const rawResItems = this._overlayLabels.residueLabels || [];
    const roHiddenSet = new Set(normalizeResidueOverrides(this.sceneAppearance?.residueOverrides).hidden);
    const resItems = roHiddenSet.size > 0
      ? rawResItems.filter((lbl) => {
          const rk = normalizeResidueKey(lbl.key);
          return !rk || !roHiddenSet.has(rk);
        })
      : rawResItems;
    const measItems = this._overlayLabels.measurements || [];
    const hasLabels = this._overlayLabels.visible && (resItems.length > 0 || measItems.length > 0);
    const hasFogOverlay = Boolean(this._fogOverlayCanvas && this._fogOverlayCanvas.style.opacity !== '0' && this._fogOverlayCanvas.width > 0);
    if ((!hasLabels && !hasFogOverlay) || typeof document === 'undefined' || typeof document.createElement !== 'function') {
      return this.canvas.toDataURL('image/png');
    }

    const w = this.canvas.width || this.canvas.clientWidth || 1;
    const h = this.canvas.height || this.canvas.clientHeight || 1;
    const offscreen = document.createElement('canvas');
    offscreen.width = w;
    offscreen.height = h;
    const ctx = offscreen.getContext('2d');
    if (!ctx) return this.canvas.toDataURL('image/png');

    if (!this.transparentBackground && this.sceneAppearance?.background !== 'transparent') {
      const bgHex = Number.isFinite(this.activeMatSet?.bgColor) ? (this.activeMatSet.bgColor >>> 0) : 0xffffff;
      ctx.fillStyle = `#${bgHex.toString(16).padStart(6, '0')}`;
      ctx.fillRect(0, 0, w, h);
    }
    ctx.drawImage(this.canvas, 0, 0, w, h);
    if (hasFogOverlay) {
      ctx.drawImage(this._fogOverlayCanvas, 0, 0, w, h);
    }

    if (!hasLabels) {
      return offscreen.toDataURL('image/png');
    }

    const scaleX = w / Math.max(1, this.canvas.clientWidth || w);
    const scaleY = h / Math.max(1, this.canvas.clientHeight || h);
    const styleKind = this._overlayLabels.style || 'halo';
    const fontSize = Math.round((this._overlayLabels.fontSize || 12) * Math.min(scaleX, scaleY));
    const textColor = this._overlayLabels.color || '#16202e';

    ctx.save();
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    ctx.font = `700 ${fontSize}px "Segoe UI", system-ui, -apple-system, sans-serif`;

    const placedLabels = [];
    const dpr = Math.max(1, Math.min(scaleX, scaleY));
    const padX = Math.round(6 * dpr);
    const padY = Math.round(3 * dpr);

    // Project all residue labels first and resolve 2D overlaps cleanly so none collide
    const projectedLabels = [];
    for (const lbl of resItems) {
      const pos = this._projectCrystalCoordToScreen(lbl.coords, w, h);
      if (!pos) continue;
      const metrics = ctx.measureText(lbl.text);
      const bw = metrics.width + padX * 2;
      const bh = fontSize + padY * 2;
      projectedLabels.push({
        text: lbl.text,
        ax: pos.x,
        ay: pos.y,
        x: pos.x,
        y: pos.y - fontSize * 0.9,
        bw,
        bh,
      });
    }

    const offsets = [
      [0, 0],
      [0, -1],
      [0, 1],
      [1, -0.6],
      [-1, -0.6],
      [1, 0.6],
      [-1, 0.6],
      [0, -2],
      [0, 2],
      [1.4, 0],
      [-1.4, 0],
      [1.2, -1.6],
      [-1.2, -1.6],
      [1.2, 1.6],
      [-1.2, 1.6],
    ];
    for (const item of projectedLabels) {
      let bestX = item.x;
      let bestY = item.y;
      const margin = 4 * dpr;
      for (const [ox, oy] of offsets) {
        const cx = Math.min(w - item.bw * 0.5 - margin, Math.max(item.bw * 0.5 + margin, item.ax + ox * (item.bw * 0.62)));
        const cy = Math.min(h - item.bh * 0.5 - margin, Math.max(item.bh * 0.5 + margin, item.ay - fontSize * 0.9 + oy * (item.bh * 1.08)));
        const collides = placedLabels.some(
          (p) =>
            Math.abs(p.x - cx) < (p.bw + item.bw) * 0.5 + margin * 0.6 &&
            Math.abs(p.y - cy) < (p.bh + item.bh) * 0.5 + margin * 0.6
        );
        if (!collides) {
          bestX = cx;
          bestY = cy;
          break;
        }
      }
      item.x = bestX;
      item.y = bestY;
      placedLabels.push(item);
    }

    for (const item of placedLabels) {
      const dist = Math.hypot(item.x - item.ax, item.y - item.ay);
      if (dist > item.bh * 0.95) {
        ctx.save();
        ctx.strokeStyle = 'rgba(22, 32, 46, 0.42)';
        ctx.lineWidth = Math.max(1, dpr * 0.9);
        ctx.beginPath();
        ctx.moveTo(item.ax, item.ay);
        ctx.lineTo(item.x, item.y);
        ctx.stroke();
        ctx.restore();
      }
      if (styleKind === 'pill') {
        ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
        ctx.strokeStyle = '#c2ccda';
        ctx.lineWidth = Math.max(1, dpr);
        ctx.beginPath();
        if (ctx.roundRect) {
          ctx.roundRect(item.x - item.bw * 0.5, item.y - item.bh * 0.5, item.bw, item.bh, item.bh * 0.5);
        } else {
          ctx.rect(item.x - item.bw * 0.5, item.y - item.bh * 0.5, item.bw, item.bh);
        }
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = textColor;
        ctx.fillText(item.text, item.x, item.y);
      } else {
        ctx.lineJoin = 'round';
        ctx.lineWidth = 3.5 * dpr;
        ctx.strokeStyle = '#ffffff';
        ctx.strokeText(item.text, item.x, item.y);
        ctx.fillStyle = textColor;
        ctx.fillText(item.text, item.x, item.y);
      }
    }

    ctx.font = `600 ${Math.round(11 * Math.min(scaleX, scaleY))}px Consolas, monospace`;
    for (const m of measItems) {
      const pos = this._computeMeasurementScreenPos(m, w, h);
      if (!pos || !m.label) continue;
      const isAngle = String(m.kind || '').toLowerCase() === 'angle';
      const accent = isAngle ? '#0f766e' : '#6d28d9';
      const metrics = ctx.measureText(m.label);
      const bw = metrics.width + 14;
      const bh = Math.round(18 * Math.min(scaleX, scaleY));
      ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(pos.x - bw * 0.5, pos.y - bh * 0.5, bw, bh, bh * 0.5);
      } else {
        ctx.rect(pos.x - bw * 0.5, pos.y - bh * 0.5, bw, bh);
      }
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = accent;
      ctx.fillText(m.label, pos.x, pos.y);
    }
    ctx.restore();
    return offscreen.toDataURL('image/png');
  }

  downloadPng(filename) {
    const url = this.exportPngDataUrl();
    if (!url) return;
    const a = document.createElement('a');
    a.download = filename || `kite_${this.complexKey}_${this.presetKey}.png`;
    a.href = url;
    a.click();
  }

  async exportGlbBlob({ includeAllComponents = false } = {}) {
    if (!this.activeSceneGroup) throw new Error('No active scene to export');
    const converted = new Map();
    const replacements = [];
    const tempNodes = [];

    try {
      if (includeAllComponents) {
        const bundle = this.cachedBundles.get(this.complexKey);
        if (bundle) {
          const present = new Set();
          this.activeSceneGroup.traverse((obj) => {
            if (obj?.isMesh && obj.userData?.kiteComponent) {
              present.add(obj.userData.kiteComponent);
            }
          });
          const appearance = normalizeSceneAppearance(this.sceneAppearance);
          const missingSet = new Set();
          for (const cid of ['surface', 'cartoon', 'pocket', 'metals']) {
            if (!present.has(cid)) missingSet.add(cid);
          }
          if (missingSet.size > 0) {
            const extraMeshes = await this._collectComponentMeshes(bundle, appearance, missingSet);
            for (const m of extraMeshes) {
              m.visible = true;
              this.activeSceneGroup.add(m);
              tempNodes.push(m);
            }
          }
          const wantLig = !present.has('ligand');
          const wantCrystalLig = Boolean(bundle.hasCrystalReference) && !present.has('crystalLigand');
          const wantHb = !present.has('hbonds');
          if (wantLig || wantCrystalLig || wantHb) {
            await this._ensureLigandGeometryForAppearance(bundle, appearance, {
              forceBuildSurface: wantLig,
              forceBuildCrystalRef: wantCrystalLig,
            });
            const extraLig = this._buildLigandGroup(bundle, appearance, {
              includeLigand: wantLig,
              includeCrystalLigand: wantCrystalLig,
              includeHbonds: wantHb,
            });
            if (extraLig.children.length > 0) {
              extraLig.visible = true;
              this.activeSceneGroup.add(extraLig);
              tempNodes.push(extraLig);
            }
          }
        }
      }

      this.activeSceneGroup.traverse((obj) => {
        if (!obj?.material) return;
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const mat of mats) {
          if (!mat) continue;
          for (const slot of GLB_EXPORT_TEXTURE_SLOTS) {
            const tex = mat[slot];
            if (!tex || !tex.isDataTexture) continue;
            let canvasTex = converted.get(tex);
            if (!canvasTex) {
              canvasTex = createCanvasTextureFromDataTexture(tex);
              if (!canvasTex) continue;
              converted.set(tex, canvasTex);
            }
            replacements.push([mat, slot, tex]);
            mat[slot] = canvasTex;
          }
        }
      });

      const exp = new GLTFExporter();
      return await new Promise((resolve, reject) => {
        exp.parse(
          this.activeSceneGroup,
          (buf) => resolve(new Blob([buf], { type: 'model/gltf-binary' })),
          (err) => reject(err),
          { binary: true, onlyVisible: false }
        );
      });
    } finally {
      for (const [mat, slot, origTex] of replacements) {
        mat[slot] = origTex;
      }
      for (const tempTex of converted.values()) {
        tempTex.dispose?.();
      }
      for (const node of tempNodes) {
        this.activeSceneGroup.remove(node);
        node.traverse((o) => {
          if (o.isMesh && o.material) {
            if (Array.isArray(o.material)) o.material.forEach((m) => m?.dispose?.());
            else o.material.dispose?.();
          }
        });
      }
    }
  }

  async downloadGlb(filename) {
    const blob = await this.exportGlbBlob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.download = filename || `kite_${this.complexKey}_${this.presetKey}.glb`;
    a.href = url;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  getBlenderScenePayload() {
    const cam = this.getCameraSnapshot() || {
      position: [0, 0, 50],
      target: [0, 0, 0],
      up: [0, 1, 0],
      fovDeg: 36,
      projection: 'perspective',
      orthoScale: 42,
    };
    const appearance = normalizeSceneAppearance(this.sceneAppearance);
    const vo = normalizeViewOptics(appearance.viewOptics);
    const env = resolveStudioEnvironment(appearance);
    const basis = this.activeBasis || computeBasisFromSnapshot(cam);

    const camDist = Math.hypot(
      cam.target[0] - cam.position[0],
      cam.target[1] - cam.position[1],
      cam.target[2] - cam.position[2]
    ) || 42;
    const nearOff = Math.min(vo.slabNearOffset, vo.slabFarOffset - 0.5);
    const farOff = Math.max(vo.slabFarOffset, nearOff + 0.5);
    const nearDist = Math.max(0.2, camDist + nearOff);
    const farDist = Math.max(nearDist + 0.5, camDist + farOff);
    const focusDist = Math.max(0.5, camDist + vo.focusOffset);
    const bgHex = `#${new THREE.Color(env.bgColor ?? 0xffffff).getHexString()}`;

    const { anchor, rigScale } = this._getProteinRigAnchorAndScale();
    const lights = (env.lights || []).map((lc) => {
      const [sr, su, sf] = lc.studioPos || [26, 34, 32];
      const worldPos = anchor
        .clone()
        .addScaledVector(basis.right, sr * rigScale)
        .addScaledVector(basis.up, su * rigScale)
        .addScaledVector(basis.forward, sf * rigScale);
      return {
        position: [worldPos.x, worldPos.y, worldPos.z],
        target: [anchor.x, anchor.y, anchor.z],
        color_hex: `#${new THREE.Color(lc.color ?? 0xffffff).getHexString()}`,
        intensity: Number(lc.intensity ?? 4.0),
        width: Number(lc.w ?? 20.0) * rigScale,
        height: Number(lc.h ?? 20.0) * rigScale,
      };
    });

    return {
      complex_id: this.complexKey || '2HYY',
      preset_id: this.presetKey || appearance.presetId || 'active-scene',
      background_hex: bgHex,
      lighting_preset: env.hdri || appearance.lighting || 'light-lab',
      env_intensity: Number(env.envIntensity ?? 1.0),
      exposure: Number(env.exposure ?? 1.0),
      view_optics: { ...vo },
      camera: {
        position: [Number(cam.position[0]), Number(cam.position[1]), Number(cam.position[2])],
        target: [Number(cam.target[0]), Number(cam.target[1]), Number(cam.target[2])],
        up: [Number(cam.up[0]), Number(cam.up[1]), Number(cam.up[2])],
        fov_deg: Number(vo.fovDeg),
        projection: vo.projection,
        ortho_scale: vo.orthoScale,
        clip_start: vo.slabEnabled ? nearDist : null,
        clip_end: vo.slabEnabled ? farDist : null,
        dof_enabled: Boolean(vo.dofEnabled && vo.projection !== 'orthographic'),
        dof_focus_distance: focusDist,
        dof_fstop: Number(vo.dofFStop),
      },
      depth_fog: {
        enabled: Boolean(vo.fogEnabled),
        front_intensity: Number(vo.fogFrontIntensity),
        back_intensity: Number(vo.fogBackIntensity),
        focus_distance: focusDist,
        clear_half_width: Number(vo.fogClearHalfWidth),
        near_distance: vo.slabEnabled ? nearDist : Math.max(0.2, focusDist - vo.fogClearHalfWidth - 28.0),
        far_distance: vo.slabEnabled ? farDist : focusDist + vo.fogClearHalfWidth + 32.0,
        color_hex: bgHex,
      },
      lights,
    };
  }

  getDiagnostics() {
    const elapsedMs = this.renderCompletedMs ?? (this.renderStartMs ? Math.round(performance.now() - this.renderStartMs) : 0);
    return {
      renderBackend: this.renderBackend,
      fallbackReason: this.fallbackReason,
      gpu: this.gpuDiagnostics,
      oidn: {
        supported: this.renderBackend === 'webgpu',
        enabled: this.useOidn,
        complete: this.oidnComplete,
        running: Boolean(this.denoiser?.running),
        progress: this.oidnProgress,
        error: this.oidnError,
        crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
      },
      timings: {
        geometryBuildMs: this.geometryBuildMs,
        bvhInitMs: this.bvhInitMs,
        renderElapsedMs: elapsedMs,
        totalRenderAndOidnMs: this.complete ? elapsedMs : null,
        samplesPerSecond: this.latestSamples?.samplesPerSecond ?? 0,
      },
      deviceLostCount: this.deviceLostCount,
      lastDeviceLostReason: this.lastDeviceLostReason,
      lastGpuError: this.lastGpuError,
      surfaceMetrics: this.surfaceMetrics,
    };
  }

  setMaxSamples(count) {
    const n = Math.max(8, Math.min(512, Math.round(Number(count) || 96)));
    this.maxSamples = n;
    if (this.pathTracer) {
      this.pathTracer.maxSamples = n;
    }
    return n;
  }

  getState() {
    const diag = this.getDiagnostics();
    return {
      renderBackend: this.renderBackend,
      fallbackReason: this.fallbackReason,
      gpu: this.gpuDiagnostics?.adapterName || 'unknown',
      complex: this.complexKey,
      preset: this.presetKey,
      stage: this.stage,
      complete: this.complete,
      triangles: this.triangles,
      buildMs: this.geometryBuildMs,
      bvhInitMs: this.bvhInitMs,
      renderElapsedMs: diag.timings.renderElapsedMs,
      samples: this.latestSamples,
      targetSamples: this.maxSamples,
      poseInfo: this.poseInfo,
      surfaceMetrics: this.surfaceMetrics,
      ligandCentroid: this.getLigandCentroid(),
      viewOptics: normalizeViewOptics(this.sceneAppearance?.viewOptics),
      diagnostics: diag,
    };
  }

  dispose() {
    this._disposed = true;
    this._pendingPose = null;
    this._pendingAppearance = null;
    this._levelAnim = null;
    if (this._wheelSettleTimer) {
      clearTimeout(this._wheelSettleTimer);
      this._wheelSettleTimer = null;
    }
    if (this._sliceRebuildTimer) {
      clearTimeout(this._sliceRebuildTimer);
      this._sliceRebuildTimer = null;
    }
    if (this._fogOverlayCanvas) {
      if (typeof this._fogOverlayCanvas.removeEventListener === 'function') {
        if (this._onFogContextLost) {
          this._fogOverlayCanvas.removeEventListener('webglcontextlost', this._onFogContextLost);
          this._onFogContextLost = null;
        }
        if (this._onFogContextRestored) {
          this._fogOverlayCanvas.removeEventListener('webglcontextrestored', this._onFogContextRestored);
          this._onFogContextRestored = null;
        }
      }
      this._disposeFogWebGL();
      if (this._fogOverlayCanvas.parentElement) {
        this._fogOverlayCanvas.parentElement.removeChild(this._fogOverlayCanvas);
      }
      this._fogOverlayCanvas = null;
    }
    this._fogGl = null;
    this._fogGlState = null;
    this._perspCamera = null;
    this._orthoCamera = null;
    this._onViewOpticsSync = null;
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    if (this.canvas && typeof this.canvas.removeEventListener === 'function') {
      if (this._onCanvasPointerDown) {
        this.canvas.removeEventListener('pointerdown', this._onCanvasPointerDown, { capture: true });
        this._onCanvasPointerDown = null;
      }
      if (this._onCanvasWheel) {
        this.canvas.removeEventListener('wheel', this._onCanvasWheel, { capture: true });
        this._onCanvasWheel = null;
      }
      if (this._onContextLost) {
        this.canvas.removeEventListener('webglcontextlost', this._onContextLost);
        this._onContextLost = null;
      }
      if (this._onContextRestored) {
        this.canvas.removeEventListener('webglcontextrestored', this._onContextRestored);
        this._onContextRestored = null;
      }
    }
    if (this._canvasDoc && typeof this._canvasDoc.removeEventListener === 'function' && this._onDocPointerUp) {
      this._canvasDoc.removeEventListener('pointerup', this._onDocPointerUp, { capture: true });
      this._canvasDoc.removeEventListener('pointercancel', this._onDocPointerUp, { capture: true });
      this._onDocPointerUp = null;
      this._canvasDoc = null;
    }
    this._disposeActiveMaterials();
    for (const b of this.cachedBundles.values()) {
      this._disposeBundle(b);
    }
    this.cachedBundles.clear();
    this._pmremGenerator?.dispose?.();
    this._pmremGenerator = null;
    this.pathTracer?.dispose();
    this.denoiser?.dispose();
    if (this.renderBackend === 'webgl2') {
      this.renderer?.dispose?.();
    }
    if (this.controls) {
      this.controls.removeEventListener?.('change', this._onControlsChange);
      this.controls.dispose();
    }
  }
}
