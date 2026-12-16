export const KITE_MAGIC_BYTES = new Uint8Array([0x4b, 0x49, 0x54, 0x45]); // "KITE"
export const KITE_PROTO_VERSION = 1;
export const KITE_HEADER_BYTES = 32;
export const POSE_HEADER_BYTES = 16;
export const MESH_CHUNK_HEADER_BYTES = 16;
export const MESH_FLAG_HAS_VERTEX_SASA = 1;
export const TRAJECTORY_FRAME_HEADER_BYTES = 32;
export const TRAJECTORY_FLAG_HAS_BOX = 1;
export const TRAJECTORY_FLAG_ALIGNED_TO_REF = 2;

export const FrameKind = Object.freeze({
  TopologyBytes: 1,
  PoseFrame: 2,
  MeshChunk: 3,
  BenchBlob: 4,
  TrajectoryFrame: 5,
});

const FNV1A_OFFSET_BASIS = 0x811c9dc5;
const FNV1A_PRIME = 0x01000193;

const IS_LITTLE_ENDIAN_HOST = (() => {
  const buf = new ArrayBuffer(2);
  new DataView(buf).setInt16(0, 256, true);
  return new Int16Array(buf)[0] === 256;
})();

/**
 * Compute FNV-1a 32-bit checksum over a byte slice.
 * @param {Uint8Array} bytes
 * @returns {number} unsigned 32-bit integer
 */
export function fnv1a32(bytes) {
  let hash = FNV1A_OFFSET_BASIS;
  for (let i = 0; i < bytes.length; i++) {
    hash ^= bytes[i];
    hash = Math.imul(hash, FNV1A_PRIME) >>> 0;
  }
  return hash >>> 0;
}

function toByteSlice(input) {
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new TypeError('Expected ArrayBuffer or ArrayBufferView');
}

/**
 * Encode a 32-byte little-endian kite-proto header + payload.
 * @param {Object} opts
 * @param {number} opts.kind
 * @param {number} [opts.flags=0]
 * @param {bigint|number} [opts.requestId=0n]
 * @param {number} [opts.elementCount=0]
 * @param {ArrayBuffer|ArrayBufferView} opts.payload
 * @returns {Uint8Array}
 */
export function encodeKiteFrame({
  kind,
  flags = 0,
  requestId = 0n,
  elementCount = 0,
  payload,
}) {
  const payloadBytes = toByteSlice(payload);
  const frame = new Uint8Array(KITE_HEADER_BYTES + payloadBytes.byteLength);
  frame.set(KITE_MAGIC_BYTES, 0);
  frame.set(payloadBytes, KITE_HEADER_BYTES);

  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  view.setUint16(4, KITE_PROTO_VERSION, true);
  view.setUint16(6, kind >>> 0, true);
  view.setUint32(8, flags >>> 0, true);
  view.setBigUint64(12, BigInt(requestId), true);
  view.setUint32(20, payloadBytes.byteLength >>> 0, true);
  view.setUint32(24, elementCount >>> 0, true);
  const checksum = fnv1a32(payloadBytes);
  view.setUint32(28, checksum, true);

  return frame;
}

/**
 * Zero-copy decode of a 32-byte little-endian kite-proto packet.
 * @param {ArrayBuffer|ArrayBufferView} input
 * @param {{ verifyChecksum?: boolean }} [options]
 */
export function decodeKiteFrame(input, { verifyChecksum = true } = {}) {
  const bytes = toByteSlice(input);
  if (bytes.byteLength < KITE_HEADER_BYTES) {
    throw new Error(`KITE frame truncated: ${bytes.byteLength} < ${KITE_HEADER_BYTES} bytes`);
  }

  for (let i = 0; i < 4; i++) {
    if (bytes[i] !== KITE_MAGIC_BYTES[i]) {
      throw new Error(`Invalid KITE magic header at byte ${i}`);
    }
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint16(4, true);
  if (version !== KITE_PROTO_VERSION) {
    throw new Error(`Unsupported KITE protocol version: ${version}`);
  }

  const kind = view.getUint16(6, true);
  const flags = view.getUint32(8, true);
  const requestId = view.getBigUint64(12, true);
  const payloadLen = view.getUint32(20, true);
  const elementCount = view.getUint32(24, true);
  const checksum = view.getUint32(28, true);

  const expectedLen = KITE_HEADER_BYTES + payloadLen;
  if (bytes.byteLength < expectedLen) {
    throw new Error(`KITE payload truncated: got ${bytes.byteLength}, expected ${expectedLen}`);
  }

  const payloadOffset = bytes.byteOffset + KITE_HEADER_BYTES;
  const payloadBytes = new Uint8Array(bytes.buffer, payloadOffset, payloadLen);
  const payloadView = new DataView(bytes.buffer, payloadOffset, payloadLen);

  let computedChecksum = checksum;
  let checksumOk = true;
  if (verifyChecksum) {
    computedChecksum = fnv1a32(payloadBytes);
    checksumOk = computedChecksum === checksum;
    if (!checksumOk) {
      throw new Error(
        `KITE checksum mismatch: expected 0x${checksum.toString(16).padStart(8, '0')}, ` +
          `got 0x${computedChecksum.toString(16).padStart(8, '0')}`
      );
    }
  }

  return {
    header: {
      version,
      kind,
      flags,
      requestId,
      payloadLen,
      elementCount,
      checksum,
      computedChecksum,
      checksumOk,
    },
    payloadBytes,
    payloadView,
  };
}

/**
 * Encode a PoseFrame payload (little-endian):
 * run_id: u32, pose_id: u32, score_kcal: f32, atom_count: u32, coords: f32[atom_count * 3]
 * @param {{ runId?: number, poseId?: number, scoreKcal?: number, coords: Float32Array | number[] }} opts
 * @returns {Uint8Array}
 */
export function encodePosePayload({ runId = 1, poseId = 0, scoreKcal = 0, coords }) {
  const floatCount = coords.length;
  if (floatCount % 3 !== 0) {
    throw new Error(`Pose coords length (${floatCount}) must be divisible by 3`);
  }
  const atomCount = floatCount / 3;
  const bytes = new Uint8Array(POSE_HEADER_BYTES + floatCount * 4);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  view.setUint32(0, runId >>> 0, true);
  view.setUint32(4, poseId >>> 0, true);
  view.setFloat32(8, scoreKcal, true);
  view.setUint32(12, atomCount >>> 0, true);

  for (let i = 0; i < floatCount; i++) {
    view.setFloat32(POSE_HEADER_BYTES + i * 4, coords[i], true);
  }
  return bytes;
}

/**
 * Zero-copy decode of a PoseFrame payload.
 * @param {ArrayBuffer|ArrayBufferView} payload
 * @returns {{ runId: number, poseId: number, scoreKcal: number, atomCount: number, coords: Float32Array }}
 */
export function decodePosePayload(payload) {
  const bytes = toByteSlice(payload);
  if (bytes.byteLength < POSE_HEADER_BYTES) {
    throw new Error(`Pose payload truncated: ${bytes.byteLength} < ${POSE_HEADER_BYTES} bytes`);
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const runId = view.getUint32(0, true);
  const poseId = view.getUint32(4, true);
  const scoreKcal = view.getFloat32(8, true);
  const atomCount = view.getUint32(12, true);

  const floatCount = atomCount * 3;
  const expectedBytes = POSE_HEADER_BYTES + floatCount * 4;
  if (bytes.byteLength < expectedBytes) {
    throw new Error(`Pose coordinates truncated: got ${bytes.byteLength}, expected ${expectedBytes}`);
  }

  const coordByteOffset = bytes.byteOffset + POSE_HEADER_BYTES;
  let coords;
  if (IS_LITTLE_ENDIAN_HOST && coordByteOffset % 4 === 0) {
    coords = new Float32Array(bytes.buffer, coordByteOffset, floatCount);
  } else {
    coords = new Float32Array(floatCount);
    for (let i = 0; i < floatCount; i++) {
      coords[i] = view.getFloat32(POSE_HEADER_BYTES + i * 4, true);
    }
  }

  return { runId, poseId, scoreKcal, atomCount, coords };
}

/**
 * Encode a MeshChunk payload (little-endian) wrapped in a 32-byte KITE binary frame.
 * @param {{ requestId?: bigint|number, metrics: object, positions: Float32Array|number[], normals: Float32Array|number[], vertexSasa?: Float32Array|number[], indices: Uint32Array|number[] }} opts
 * @returns {Uint8Array}
 */
export function encodeMeshChunkFrame({
  requestId = 1n,
  metrics = {},
  positions,
  normals,
  vertexSasa = null,
  indices,
}) {
  const posLen = positions.length;
  if (posLen % 3 !== 0) {
    throw new Error(`Mesh positions length (${posLen}) must be divisible by 3`);
  }
  const vertexCount = posLen / 3;
  if (normals.length !== posLen) {
    throw new Error(`Mesh normals length (${normals.length}) must match positions length (${posLen})`);
  }
  const hasSasa = Boolean(vertexSasa && vertexSasa.length > 0);
  if (hasSasa && vertexSasa.length !== vertexCount) {
    throw new Error(`Mesh vertexSasa length (${vertexSasa.length}) must match vertexCount (${vertexCount})`);
  }
  const indexCount = indices.length;
  if (indexCount % 3 !== 0) {
    throw new Error(`Mesh indices length (${indexCount}) must be divisible by 3`);
  }

  const metaJson = new TextEncoder().encode(JSON.stringify(metrics));
  const metaLen = metaJson.byteLength;
  const metaPaddedLen = (metaLen + 3) & ~3;
  const flags = hasSasa ? MESH_FLAG_HAS_VERTEX_SASA : 0;

  const posBytes = posLen * 4;
  const normBytes = posLen * 4;
  const sasaBytes = hasSasa ? vertexCount * 4 : 0;
  const idxBytes = indexCount * 4;
  const payload = new Uint8Array(
    MESH_CHUNK_HEADER_BYTES + metaPaddedLen + posBytes + normBytes + sasaBytes + idxBytes
  );
  const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
  dv.setUint32(0, vertexCount >>> 0, true);
  dv.setUint32(4, indexCount >>> 0, true);
  dv.setUint32(8, metaLen >>> 0, true);
  dv.setUint32(12, flags >>> 0, true);
  payload.set(metaJson, MESH_CHUNK_HEADER_BYTES);

  let off = MESH_CHUNK_HEADER_BYTES + metaPaddedLen;
  for (let i = 0; i < posLen; i++) dv.setFloat32(off + i * 4, positions[i], true);
  off += posBytes;
  for (let i = 0; i < posLen; i++) dv.setFloat32(off + i * 4, normals[i], true);
  off += normBytes;
  if (hasSasa) {
    for (let i = 0; i < vertexCount; i++) dv.setFloat32(off + i * 4, vertexSasa[i], true);
    off += sasaBytes;
  }
  for (let i = 0; i < indexCount; i++) dv.setUint32(off + i * 4, indices[i] >>> 0, true);

  return encodeKiteFrame({
    kind: FrameKind.MeshChunk,
    requestId,
    elementCount: vertexCount,
    payload,
  });
}

/**
 * Zero-copy decode of a complete 32-byte-framed MeshChunk packet.
 * @param {ArrayBuffer|ArrayBufferView} frameBytes
 * @param {{ verifyChecksum?: boolean }} [options]
 */
export function decodeMeshChunkFrame(frameBytes, { verifyChecksum = true } = {}) {
  const { header, payloadBytes, payloadView } = decodeKiteFrame(frameBytes, { verifyChecksum });
  if (header.kind !== FrameKind.MeshChunk) {
    throw new Error(`Expected MeshChunk frame (3), got kind ${header.kind}`);
  }
  if (payloadBytes.byteLength < MESH_CHUNK_HEADER_BYTES) {
    throw new Error(
      `MeshChunk payload truncated: ${payloadBytes.byteLength} < ${MESH_CHUNK_HEADER_BYTES} bytes`
    );
  }

  const vertexCount = payloadView.getUint32(0, true);
  const indexCount = payloadView.getUint32(4, true);
  const metaLen = payloadView.getUint32(8, true);
  const flags = payloadView.getUint32(12, true);
  const hasSasa = (flags & MESH_FLAG_HAS_VERTEX_SASA) !== 0;

  const metaPaddedLen = (metaLen + 3) & ~3;
  const posBytes = vertexCount * 12;
  const normBytes = posBytes;
  const sasaBytes = hasSasa ? vertexCount * 4 : 0;
  const idxBytes = indexCount * 4;
  const expectedLen =
    MESH_CHUNK_HEADER_BYTES + metaPaddedLen + posBytes + normBytes + sasaBytes + idxBytes;
  if (payloadBytes.byteLength !== expectedLen) {
    throw new Error(
      `MeshChunk payload length mismatch: got ${payloadBytes.byteLength}, expected ${expectedLen}`
    );
  }

  const metaSlice = payloadBytes.subarray(MESH_CHUNK_HEADER_BYTES, MESH_CHUNK_HEADER_BYTES + metaLen);
  const metrics = JSON.parse(new TextDecoder().decode(metaSlice));

  const readF32Slice = (relOff, count) => {
    const absOff = payloadBytes.byteOffset + relOff;
    if (IS_LITTLE_ENDIAN_HOST && absOff % 4 === 0) {
      return new Float32Array(payloadBytes.buffer, absOff, count);
    }
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = payloadView.getFloat32(relOff + i * 4, true);
    return out;
  };
  const readU32Slice = (relOff, count) => {
    const absOff = payloadBytes.byteOffset + relOff;
    if (IS_LITTLE_ENDIAN_HOST && absOff % 4 === 0) {
      return new Uint32Array(payloadBytes.buffer, absOff, count);
    }
    const out = new Uint32Array(count);
    for (let i = 0; i < count; i++) out[i] = payloadView.getUint32(relOff + i * 4, true);
    return out;
  };

  const posOff = MESH_CHUNK_HEADER_BYTES + metaPaddedLen;
  const normOff = posOff + posBytes;
  const sasaOff = normOff + normBytes;
  const idxOff = sasaOff + sasaBytes;

  const positions = readF32Slice(posOff, vertexCount * 3);
  const normals = readF32Slice(normOff, vertexCount * 3);
  const vertexSasa = hasSasa ? readF32Slice(sasaOff, vertexCount) : new Float32Array(0);
  const indices = readU32Slice(idxOff, indexCount);

  return {
    header,
    metrics,
    positions,
    normals,
    vertexSasa,
    indices,
  };
}

/**
 * Encode one MD TrajectoryFrame payload wrapped in a 32-byte KITE binary frame.
 * @param {Object} opts
 * @returns {Uint8Array}
 */
export function encodeTrajectoryFrame({
  requestId = 1n,
  frameIndex = 0,
  totalFrames = 1,
  step = 0,
  timePs = 0,
  alignedToRef = false,
  rmsdAngstrom = null,
  rgAngstrom = null,
  boxAngstrom = null,
  coords,
}) {
  const len = coords?.length ?? 0;
  if (len % 3 !== 0) {
    throw new Error(`Trajectory coords length (${len}) must be divisible by 3`);
  }
  const atomCount = len / 3;
  const hasBox = Boolean(boxAngstrom && boxAngstrom.length === 9);
  const flags =
    (hasBox ? TRAJECTORY_FLAG_HAS_BOX : 0) |
    (alignedToRef ? TRAJECTORY_FLAG_ALIGNED_TO_REF : 0);
  const boxBytes = hasBox ? 36 : 0;
  const payload = new Uint8Array(TRAJECTORY_FRAME_HEADER_BYTES + boxBytes + len * 4);
  const dv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);

  dv.setUint32(0, frameIndex >>> 0, true);
  dv.setUint32(4, totalFrames >>> 0, true);
  dv.setInt32(8, step | 0, true);
  dv.setFloat32(12, Number(timePs) || 0, true);
  dv.setUint32(16, atomCount >>> 0, true);
  dv.setUint32(20, flags >>> 0, true);
  dv.setFloat32(
    24,
    rmsdAngstrom !== null && rmsdAngstrom !== undefined && Number.isFinite(Number(rmsdAngstrom))
      ? Number(rmsdAngstrom)
      : Number.NaN,
    true
  );
  dv.setFloat32(
    28,
    rgAngstrom !== null && rgAngstrom !== undefined && Number.isFinite(Number(rgAngstrom))
      ? Number(rgAngstrom)
      : Number.NaN,
    true
  );

  let off = TRAJECTORY_FRAME_HEADER_BYTES;
  if (hasBox) {
    for (let i = 0; i < 9; i++) dv.setFloat32(off + i * 4, Number(boxAngstrom[i]) || 0, true);
    off += 36;
  }
  for (let i = 0; i < len; i++) {
    dv.setFloat32(off + i * 4, coords[i], true);
  }

  return encodeKiteFrame({
    kind: FrameKind.TrajectoryFrame,
    requestId,
    elementCount: atomCount,
    payload,
  });
}

/**
 * Zero-copy decode of a complete 32-byte-framed TrajectoryFrame packet.
 * @param {ArrayBuffer|ArrayBufferView} frameBytes
 * @param {{ verifyChecksum?: boolean }} [options]
 */
export function decodeTrajectoryFrame(frameBytes, { verifyChecksum = true } = {}) {
  const { header, payloadBytes, payloadView } = decodeKiteFrame(frameBytes, { verifyChecksum });
  if (header.kind !== FrameKind.TrajectoryFrame) {
    throw new Error(`Expected TrajectoryFrame (5), got kind ${header.kind}`);
  }
  if (payloadBytes.byteLength < TRAJECTORY_FRAME_HEADER_BYTES) {
    throw new Error(
      `TrajectoryFrame payload truncated: ${payloadBytes.byteLength} < ${TRAJECTORY_FRAME_HEADER_BYTES} bytes`
    );
  }

  const frameIndex = payloadView.getUint32(0, true);
  const totalFrames = payloadView.getUint32(4, true);
  const step = payloadView.getInt32(8, true);
  const timePs = payloadView.getFloat32(12, true);
  const atomCount = payloadView.getUint32(16, true);
  const flags = payloadView.getUint32(20, true);
  const rawRmsd = payloadView.getFloat32(24, true);
  const rawRg = payloadView.getFloat32(28, true);

  const hasBox = (flags & TRAJECTORY_FLAG_HAS_BOX) !== 0;
  const alignedToRef = (flags & TRAJECTORY_FLAG_ALIGNED_TO_REF) !== 0;
  const boxBytes = hasBox ? 36 : 0;
  const coordCount = atomCount * 3;
  const expectedLen = TRAJECTORY_FRAME_HEADER_BYTES + boxBytes + coordCount * 4;
  if (payloadBytes.byteLength !== expectedLen) {
    throw new Error(
      `TrajectoryFrame payload length mismatch: got ${payloadBytes.byteLength}, expected ${expectedLen}`
    );
  }

  const readF32Slice = (relOff, count) => {
    const absOff = payloadBytes.byteOffset + relOff;
    if (IS_LITTLE_ENDIAN_HOST && absOff % 4 === 0) {
      return new Float32Array(payloadBytes.buffer, absOff, count);
    }
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = payloadView.getFloat32(relOff + i * 4, true);
    return out;
  };

  let off = TRAJECTORY_FRAME_HEADER_BYTES;
  const boxAngstrom = hasBox ? readF32Slice(off, 9) : null;
  if (hasBox) off += 36;
  const coords = readF32Slice(off, coordCount);

  return {
    header,
    frameIndex,
    totalFrames,
    step,
    timePs,
    atomCount,
    flags,
    alignedToRef,
    rmsdAngstrom: Number.isFinite(rawRmsd) ? rawRmsd : null,
    rgAngstrom: Number.isFinite(rawRg) ? rawRg : null,
    boxAngstrom,
    coords,
  };
}
