/**
 * Pure TypeScript display-space linear-light alpha compositor, PNG `pHYs` DPI injector,
 * and Baseline uncompressed TIFF writer (Zero GPL, Node & Browser testable).
 */

const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

const SRGB_TO_LINEAR_LUT = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i += 1) {
    const c = i / 255;
    lut[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  }
  return lut;
})();

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[n] = c >>> 0;
  }
  return tbl;
})();

export function crc32(bytes, start = 0, end = bytes.length) {
  let c = 0xffffffff;
  for (let i = start; i < end; i += 1) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function srgbByteToLinear(u8) {
  return SRGB_TO_LINEAR_LUT[Math.max(0, Math.min(255, u8 | 0))];
}

export function linearToSrgbByte(lin) {
  const c = Math.max(0, Math.min(1, Number(lin) || 0));
  const srgb = c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055;
  return Math.max(0, Math.min(255, Math.round(srgb * 255)));
}

export function parseHexRgb(hexStr, fallback = [255, 255, 255]) {
  let raw = String(hexStr || '')
    .trim()
    .replace(/^#/, '');
  if (raw.length === 3) {
    raw = raw
      .split('')
      .map((ch) => ch + ch)
      .join('');
  }
  if (!/^[0-9a-fA-F]{6}$/.test(raw)) {
    return fallback;
  }
  return [
    parseInt(raw.slice(0, 2), 16),
    parseInt(raw.slice(2, 4), 16),
    parseInt(raw.slice(4, 6), 16),
  ];
}

/**
 * Composites unpremultiplied foreground RGBA `[0..255]` over white, solid, gradient,
 * radial studio vignette, or keeps alpha unchanged for transparent backgrounds — strictly
 * in linear light so anti-aliased edges show zero dark sRGB halo and `#FFFFFF` maps to exact `255`.
 *
 * @param {Uint8Array | Uint8ClampedArray} fgRgba
 * @param {number} width
 * @param {number} height
 * @param {{ mode?: 'white'|'solid'|'gradient'|'radial'|'transparent', colorHex?: string, gradientTopHex?: string, gradientBottomHex?: string, centerHex?: string, edgeHex?: string, radialRadius?: number }} [bgSpec]
 * @returns {Uint8ClampedArray}
 */
export function compositeLinearRgba(fgRgba, width, height, bgSpec = {}) {
  const expected = Math.max(0, Math.round(width) * Math.round(height) * 4);
  if (!fgRgba || fgRgba.length < expected || width <= 0 || height <= 0) {
    throw new Error('compositeLinearRgba received invalid buffer or dimensions');
  }

  const mode = String(bgSpec?.mode || 'white').toLowerCase();
  if (mode === 'transparent') {
    return new Uint8ClampedArray(fgRgba.subarray(0, expected));
  }

  const out = new Uint8ClampedArray(expected);
  const w = Math.round(width);
  const h = Math.round(height);
  const isRadial = mode === 'radial';

  let topLin;
  let botLin;
  if (isRadial) {
    const centerRgb = parseHexRgb(bgSpec?.centerHex || bgSpec?.gradientTopHex, [246, 244, 240]);
    const edgeRgb = parseHexRgb(bgSpec?.edgeHex || bgSpec?.gradientBottomHex, [226, 230, 236]);
    topLin = centerRgb.map(srgbByteToLinear);
    botLin = edgeRgb.map(srgbByteToLinear);
  } else if (mode === 'gradient') {
    const topRgb = parseHexRgb(bgSpec?.gradientTopHex, [27, 36, 52]);
    const botRgb = parseHexRgb(bgSpec?.gradientBottomHex, [12, 17, 27]);
    topLin = topRgb.map(srgbByteToLinear);
    botLin = botRgb.map(srgbByteToLinear);
  } else {
    const solidRgb = mode === 'white' ? [255, 255, 255] : parseHexRgb(bgSpec?.colorHex, [255, 255, 255]);
    topLin = solidRgb.map(srgbByteToLinear);
    botLin = topLin;
  }

  const cx = (w - 1) * 0.5;
  const cy = (h - 1) * 0.5;
  const radialScale = Number(bgSpec?.radialRadius) || 1.05;
  const invMaxR = 1 / Math.max(1, Math.hypot(cx, cy) * radialScale);
  const invH = h > 1 ? 1 / (h - 1) : 0;

  for (let y = 0; y < h; y += 1) {
    const ty = y * invH;
    const rowR = topLin[0] + (botLin[0] - topLin[0]) * ty;
    const rowG = topLin[1] + (botLin[1] - topLin[1]) * ty;
    const rowB = topLin[2] + (botLin[2] - topLin[2]) * ty;
    const rowOff = y * w * 4;
    const dy = y - cy;

    for (let x = 0; x < w; x += 1) {
      let bgR = rowR;
      let bgG = rowG;
      let bgB = rowB;
      if (isRadial) {
        const dx = x - cx;
        const u = Math.min(1, Math.hypot(dx, dy) * invMaxR);
        const t = u * u * u * (u * (u * 6 - 15) + 10);
        bgR = topLin[0] + (botLin[0] - topLin[0]) * t;
        bgG = topLin[1] + (botLin[1] - topLin[1]) * t;
        bgB = topLin[2] + (botLin[2] - topLin[2]) * t;
      }

      const idx = rowOff + x * 4;
      const aByte = fgRgba[idx + 3];
      if (aByte === 255) {
        out[idx] = fgRgba[idx];
        out[idx + 1] = fgRgba[idx + 1];
        out[idx + 2] = fgRgba[idx + 2];
        out[idx + 3] = 255;
      } else if (aByte === 0) {
        out[idx] = linearToSrgbByte(bgR);
        out[idx + 1] = linearToSrgbByte(bgG);
        out[idx + 2] = linearToSrgbByte(bgB);
        out[idx + 3] = 255;
      } else {
        const a = aByte / 255;
        const invA = 1 - a;
        out[idx] = linearToSrgbByte(srgbByteToLinear(fgRgba[idx]) * a + bgR * invA);
        out[idx + 1] = linearToSrgbByte(srgbByteToLinear(fgRgba[idx + 1]) * a + bgG * invA);
        out[idx + 2] = linearToSrgbByte(srgbByteToLinear(fgRgba[idx + 2]) * a + bgB * invA);
        out[idx + 3] = 255;
      }
    }
  }
  return out;
}

function readU32BE(buf, offset) {
  return (
    ((buf[offset] << 24) |
      (buf[offset + 1] << 16) |
      (buf[offset + 2] << 8) |
      buf[offset + 3]) >>>
    0
  );
}

function writeU32BE(buf, offset, value) {
  buf[offset] = (value >>> 24) & 0xff;
  buf[offset + 1] = (value >>> 16) & 0xff;
  buf[offset + 2] = (value >>> 8) & 0xff;
  buf[offset + 3] = value & 0xff;
}

/**
 * Splices or replaces the PNG `pHYs` chunk immediately after `IHDR` with exact physical
 * pixels-per-meter metadata derived from `dpi` (e.g. `600 DPI -> 23622 px/m`).
 *
 * @param {Uint8Array} pngBytes
 * @param {number} [dpi=300]
 * @returns {Uint8Array}
 */
export function injectPngPhysDpi(pngBytes, dpi = 300) {
  if (!pngBytes || pngBytes.length < 33) {
    throw new Error('Invalid PNG buffer');
  }
  for (let i = 0; i < PNG_SIG.length; i += 1) {
    if (pngBytes[i] !== PNG_SIG[i]) {
      throw new Error('Missing PNG header signature');
    }
  }

  const cleanDpi = Math.max(72, Math.min(2400, Math.round(Number(dpi) || 300)));
  const ppm = Math.round(cleanDpi / 0.0254);

  const physChunk = new Uint8Array(4 + 4 + 9 + 4);
  writeU32BE(physChunk, 0, 9);
  physChunk[4] = 0x70; // 'p'
  physChunk[5] = 0x48; // 'H'
  physChunk[6] = 0x59; // 'Y'
  physChunk[7] = 0x73; // 's'
  writeU32BE(physChunk, 8, ppm);
  writeU32BE(physChunk, 12, ppm);
  physChunk[16] = 1; // meters
  const physCrc = crc32(physChunk, 4, 17);
  writeU32BE(physChunk, 17, physCrc);

  const chunks = [];
  let offset = 8;
  let insertedPhys = false;
  while (offset + 12 <= pngBytes.length) {
    const len = readU32BE(pngBytes, offset);
    const totalLen = 12 + len;
    if (offset + totalLen > pngBytes.length) {
      break;
    }
    const type = String.fromCharCode(
      pngBytes[offset + 4],
      pngBytes[offset + 5],
      pngBytes[offset + 6],
      pngBytes[offset + 7]
    );
    if (type !== 'pHYs') {
      chunks.push(pngBytes.subarray(offset, offset + totalLen));
      if (type === 'IHDR' && !insertedPhys) {
        chunks.push(physChunk);
        insertedPhys = true;
      }
    }
    offset += totalLen;
    if (type === 'IEND') break;
  }

  const outLen = PNG_SIG.length + chunks.reduce((sum, c) => sum + c.length, 0);
  const out = new Uint8Array(outLen);
  out.set(PNG_SIG, 0);
  let pos = PNG_SIG.length;
  for (const chunk of chunks) {
    out.set(chunk, pos);
    pos += chunk.length;
  }
  return out;
}

/**
 * Parses DPI from a PNG's `pHYs` chunk (returns null if missing or non-meter units).
 *
 * @param {Uint8Array} pngBytes
 * @returns {number | null}
 */
export function readPngPhysDpi(pngBytes) {
  if (!pngBytes || pngBytes.length < 33) return null;
  let offset = 8;
  while (offset + 12 <= pngBytes.length) {
    const len = readU32BE(pngBytes, offset);
    if (offset + 12 + len > pngBytes.length) break;
    const type = String.fromCharCode(
      pngBytes[offset + 4],
      pngBytes[offset + 5],
      pngBytes[offset + 6],
      pngBytes[offset + 7]
    );
    if (type === 'pHYs' && len === 9) {
      const ppmX = readU32BE(pngBytes, offset + 8);
      const unit = pngBytes[offset + 16];
      if (unit === 1 && ppmX > 0) {
        return Math.round(ppmX * 0.0254);
      }
      return null;
    }
    offset += 12 + len;
    if (type === 'IEND') break;
  }
  return null;
}

/**
 * Encodes an 8-bit Baseline Uncompressed Little-Endian TIFF with exact X/Y DPI tags
 * ready for journal submission (Nature / Science / ACS).
 *
 * @param {Uint8Array | Uint8ClampedArray} rgbaBytes
 * @param {number} width
 * @param {number} height
 * @param {{ dpi?: number, includeAlpha?: boolean }} [options]
 * @returns {Uint8Array}
 */
export function encodeUncompressedTiff(rgbaBytes, width, height, { dpi = 300, includeAlpha = false } = {}) {
  const w = Math.round(width);
  const h = Math.round(height);
  if (w <= 0 || h <= 0 || !rgbaBytes || rgbaBytes.length < w * h * 4) {
    throw new Error('encodeUncompressedTiff received invalid dimensions or RGBA buffer');
  }
  const cleanDpi = Math.max(72, Math.min(2400, Math.round(Number(dpi) || 300)));
  const spp = includeAlpha ? 4 : 3;
  const pixelBytesLen = w * h * spp;

  const entries = [
    { tag: 256, type: 4, count: 1, value: w }, // ImageWidth
    { tag: 257, type: 4, count: 1, value: h }, // ImageLength
    { tag: 258, type: 3, count: spp, arrayShorts: includeAlpha ? [8, 8, 8, 8] : [8, 8, 8] }, // BitsPerSample
    { tag: 259, type: 3, count: 1, value: 1 }, // Compression = Uncompressed
    { tag: 262, type: 3, count: 1, value: 2 }, // PhotometricInterpretation = RGB
    { tag: 273, type: 4, count: 1, isStripOffset: true }, // StripOffsets
    { tag: 277, type: 3, count: 1, value: spp }, // SamplesPerPixel
    { tag: 278, type: 4, count: 1, value: h }, // RowsPerStrip
    { tag: 279, type: 4, count: 1, value: pixelBytesLen }, // StripByteCounts
    { tag: 282, type: 5, count: 1, rational: [cleanDpi, 1] }, // XResolution
    { tag: 283, type: 5, count: 1, rational: [cleanDpi, 1] }, // YResolution
    { tag: 296, type: 3, count: 1, value: 2 }, // ResolutionUnit = Inch
  ];
  if (includeAlpha) {
    entries.push({ tag: 338, type: 3, count: 1, value: 2 }); // ExtraSamples = Unassociated Alpha
  }
  entries.sort((a, b) => a.tag - b.tag);

  const ifdOffset = 8;
  const ifdSize = 2 + entries.length * 12 + 4;
  let extraOffset = ifdOffset + ifdSize;
  if (extraOffset % 2 !== 0) extraOffset += 1;

  for (const ent of entries) {
    if (ent.arrayShorts) {
      ent.outOffset = extraOffset;
      extraOffset += ent.arrayShorts.length * 2;
    } else if (ent.rational) {
      ent.outOffset = extraOffset;
      extraOffset += 8;
    }
  }
  if (extraOffset % 4 !== 0) {
    extraOffset += 4 - (extraOffset % 4);
  }
  const stripOffset = extraOffset;
  const totalBytes = stripOffset + pixelBytesLen;

  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);

  // Header: Little-endian 'II', magic 42, IFD offset 8
  out[0] = 0x49;
  out[1] = 0x49;
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifdOffset, true);

  dv.setUint16(ifdOffset, entries.length, true);
  entries.forEach((ent, idx) => {
    const pos = ifdOffset + 2 + idx * 12;
    dv.setUint16(pos, ent.tag, true);
    dv.setUint16(pos + 2, ent.type, true);
    dv.setUint32(pos + 4, ent.count, true);
    if (ent.isStripOffset) {
      dv.setUint32(pos + 8, stripOffset, true);
    } else if (ent.arrayShorts) {
      dv.setUint32(pos + 8, ent.outOffset, true);
      ent.arrayShorts.forEach((s, si) => {
        dv.setUint16(ent.outOffset + si * 2, s, true);
      });
    } else if (ent.rational) {
      dv.setUint32(pos + 8, ent.outOffset, true);
      dv.setUint32(ent.outOffset, ent.rational[0], true);
      dv.setUint32(ent.outOffset + 4, ent.rational[1], true);
    } else if (ent.type === 3 && ent.count === 1) {
      dv.setUint16(pos + 8, ent.value, true);
    } else {
      dv.setUint32(pos + 8, ent.value, true);
    }
  });
  dv.setUint32(ifdOffset + 2 + entries.length * 12, 0, true);

  // Write tightly packed RGB or RGBA pixel strips
  if (includeAlpha) {
    out.set(rgbaBytes.subarray(0, pixelBytesLen), stripOffset);
  } else {
    let dst = stripOffset;
    const totalPixels = w * h;
    for (let i = 0; i < totalPixels; i += 1) {
      const src = i * 4;
      out[dst++] = rgbaBytes[src];
      out[dst++] = rgbaBytes[src + 1];
      out[dst++] = rgbaBytes[src + 2];
    }
  }
  return out;
}

/**
 * Decodes raw transparent Blender PNG bytes in a browser/WebView, performs linear-light
 * display-space alpha-over compositing, encodes a DPI-tagged PNG, and returns both PNG
 * bytes and the composited RGBA buffer (for instant TIFF export without extra decoding).
 *
 * @param {Uint8Array} rawPngBytes
 * @param {object} bgSpec
 * @param {{ dpi?: number }} [options]
 * @returns {Promise<{ pngBytes: Uint8Array, rgbaBytes: Uint8ClampedArray, width: number, height: number }>}
 */
export async function compositePngBytesInBrowser(rawPngBytes, bgSpec = {}, { dpi = 300 } = {}) {
  const bytes = rawPngBytes instanceof Uint8Array ? rawPngBytes : new Uint8Array(rawPngBytes);
  const blob = new Blob([bytes], { type: 'image/png' });

  let width = 0;
  let height = 0;
  let fgData = null;

  if (typeof createImageBitmap === 'function') {
    const bmp = await createImageBitmap(blob, { premultiplyAlpha: 'none' }).catch(() =>
      createImageBitmap(blob)
    );
    width = bmp.width;
    height = bmp.height;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bmp, 0, 0);
    bmp.close?.();
    fgData = ctx.getImageData(0, 0, width, height).data;
  } else {
    const url = URL.createObjectURL(blob);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = (e) => reject(e);
        el.src = url;
      });
      width = img.naturalWidth || img.width;
      height = img.naturalHeight || img.height;
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(img, 0, 0);
      fgData = ctx.getImageData(0, 0, width, height).data;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  const rgbaBytes = compositeLinearRgba(fgData, width, height, bgSpec);
  const mode = String(bgSpec?.mode || 'white').toLowerCase();
  if (mode === 'transparent') {
    return {
      pngBytes: injectPngPhysDpi(bytes, dpi),
      rgbaBytes,
      width,
      height,
    };
  }

  const outCanvas = document.createElement('canvas');
  outCanvas.width = width;
  outCanvas.height = height;
  const outCtx = outCanvas.getContext('2d');
  outCtx.putImageData(new ImageData(rgbaBytes, width, height), 0, 0);
  const rawCompBlob = await new Promise((resolve, reject) => {
    outCanvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error('Failed to encode composited PNG'))),
      'image/png'
    );
  });
  const compPng = new Uint8Array(await rawCompBlob.arrayBuffer());
  return {
    pngBytes: injectPngPhysDpi(compPng, dpi),
    rgbaBytes,
    width,
    height,
  };
}
