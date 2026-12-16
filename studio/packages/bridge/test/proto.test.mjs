import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  KITE_HEADER_BYTES,
  KITE_PROTO_VERSION,
  FrameKind,
  fnv1a32,
  encodeKiteFrame,
  decodeKiteFrame,
  encodePosePayload,
  decodePosePayload,
  encodeMeshChunkFrame,
  decodeMeshChunkFrame,
  encodeTrajectoryFrame,
  decodeTrajectoryFrame,
  TRAJECTORY_FLAG_HAS_BOX,
  TRAJECTORY_FLAG_ALIGNED_TO_REF,
} from '../src/proto.js';
import { createKiteBridge } from '../src/bridge.js';
import { KiteErrorCode, KiteStudioError } from '../src/dockingConfig.js';

test('static demo assets follow the page subpath and reuse the same PDB bytes', async (t) => {
  const page = new URL('https://example.test/studio/?tab=analyze');
  const requested = [];
  t.mock.method(globalThis, 'fetch', async (file) => {
    const url = new URL(file, page);
    requested.push(url.pathname);
    const id = url.pathname.split('/').at(-1);
    return new Response(fs.readFileSync(new URL(`../../../apps/shell-tauri/public/data/${id}`, import.meta.url)));
  });

  const bridge = createKiteBridge();
  assert.equal(bridge.transportKind, 'vite-static');
  for (const id of ['2HYY', '3HTB', '4DFR']) {
    const raw = await bridge.loadRawPdbText(id);
    assert.match(raw, /^HEADER/);
    await bridge.loadComplexPdb(id);
  }
  assert.deepEqual(requested, [
    '/studio/data/2HYY.pdb',
    '/studio/data/3HTB.pdb',
    '/studio/data/4DFR.pdb',
  ]);
});

test('fnv1a32 matches standard test vectors', () => {
  const empty = new Uint8Array(0);
  assert.equal(fnv1a32(empty), 0x811c9dc5);

  const abc = new TextEncoder().encode('foobar');
  assert.equal(fnv1a32(abc), 0xbf9cf968);
});

test('encodeKiteFrame and decodeKiteFrame preserve exact 32-byte little-endian header', () => {
  const payload = new TextEncoder().encode('ATOM      1  N   PRO A   1');
  const reqId = 0x123456789abcdef0n;
  const frame = encodeKiteFrame({
    kind: FrameKind.TopologyBytes,
    flags: 7,
    requestId: reqId,
    elementCount: 42,
    payload,
  });

  // Verify raw magic bytes and layout directly
  assert.equal(String.fromCharCode(...frame.slice(0, 4)), 'KITE');
  const dv = new DataView(frame.buffer);
  assert.equal(dv.getUint16(4, true), KITE_PROTO_VERSION);
  assert.equal(dv.getUint16(6, true), FrameKind.TopologyBytes);
  assert.equal(dv.getUint32(8, true), 7);
  assert.equal(dv.getBigUint64(12, true), reqId);
  assert.equal(dv.getUint32(20, true), payload.byteLength);
  assert.equal(dv.getUint32(24, true), 42);
  assert.equal(dv.getUint32(28, true), fnv1a32(payload));
  assert.equal(frame.byteLength, KITE_HEADER_BYTES + payload.byteLength);

  const decoded = decodeKiteFrame(frame.buffer);
  assert.equal(decoded.header.version, 1);
  assert.equal(decoded.header.kind, FrameKind.TopologyBytes);
  assert.equal(decoded.header.flags, 7);
  assert.equal(decoded.header.requestId, reqId);
  assert.equal(decoded.header.payloadLen, payload.byteLength);
  assert.equal(decoded.header.elementCount, 42);
  assert.equal(decoded.header.checksumOk, true);
  assert.equal(new TextDecoder().decode(decoded.payloadBytes), 'ATOM      1  N   PRO A   1');
});

test('decodeKiteFrame rejects corrupted payload checksum', () => {
  const frame = encodeKiteFrame({
    kind: FrameKind.BenchBlob,
    requestId: 99n,
    elementCount: 16,
    payload: new Uint8Array(16).fill(0x5a),
  });
  frame[KITE_HEADER_BYTES + 3] ^= 0xff;
  assert.throws(() => decodeKiteFrame(frame.buffer), /checksum mismatch/);
});

test('PoseFrame zero-copy round-trip', () => {
  const coords = new Float32Array([1.25, -2.5, 3.75, 4.5, 5.125, -6.25]);
  const payload = encodePosePayload({
    runId: 17,
    poseId: 9,
    scoreKcal: -10.5,
    coords,
  });
  const frame = encodeKiteFrame({
    kind: FrameKind.PoseFrame,
    requestId: 500n,
    elementCount: 2,
    payload,
  });

  const decoded = decodeKiteFrame(frame.buffer);
  assert.equal(decoded.header.kind, FrameKind.PoseFrame);
  const pose = decodePosePayload(decoded.payloadBytes);
  assert.equal(pose.runId, 17);
  assert.equal(pose.poseId, 9);
  assert.equal(pose.scoreKcal, -10.5);
  assert.equal(pose.atomCount, 2);
  assert.equal(pose.coords.length, 6);
  assert.equal(pose.coords[0], 1.25);
  assert.equal(pose.coords[5], -6.25);
  // Zero-copy check: shares underlying ArrayBuffer
  assert.equal(pose.coords.buffer, frame.buffer);
});

test('MeshChunk zero-copy round-trip preserves metrics, alignment, and vertexSasa', () => {
  const metrics = {
    mode: 'ses',
    probe_radius_angstrom: 1.4,
    total_sasa_angstrom2: 5120.5,
    clashing_ligand_atoms: 0,
    note: 'abc',
  };
  const positions = new Float32Array([0, 0, 0, 1.5, 0, 0, 0, 1.5, 0]);
  const normals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const vertexSasa = new Float32Array([0.1, 0.6, 0.9]);
  const indices = new Uint32Array([0, 1, 2]);

  const frame = encodeMeshChunkFrame({
    requestId: 33n,
    metrics,
    positions,
    normals,
    vertexSasa,
    indices,
  });
  const decoded = decodeMeshChunkFrame(frame.buffer);
  assert.equal(decoded.header.kind, FrameKind.MeshChunk);
  assert.equal(decoded.header.requestId, 33n);
  assert.deepEqual(decoded.metrics, metrics);
  assert.deepEqual(Array.from(decoded.positions), Array.from(positions));
  assert.deepEqual(Array.from(decoded.normals), Array.from(normals));
  assert.ok(Math.abs(decoded.vertexSasa[1] - 0.6) < 1e-6);
  assert.deepEqual(Array.from(decoded.indices), [0, 1, 2]);
  assert.equal(decoded.positions.buffer, frame.buffer);
  assert.equal(decoded.indices.buffer, frame.buffer);
});

test('TrajectoryFrame zero-copy round-trip preserves box, metrics, and coords', () => {
  const coords = new Float32Array([1.5, -2.25, 3.75, 9.5, 10.25, -11.5]);
  const boxAngstrom = new Float32Array([42, 0, 0, 0, 44, 0, 0, 0, 46]);
  const frame = encodeTrajectoryFrame({
    requestId: 88n,
    frameIndex: 4,
    totalFrames: 25,
    step: 8000,
    timePs: 16.0,
    alignedToRef: true,
    rmsdAngstrom: 1.25,
    rgAngstrom: 19.5,
    boxAngstrom,
    coords,
  });

  const decoded = decodeTrajectoryFrame(frame.buffer);
  assert.equal(decoded.header.kind, FrameKind.TrajectoryFrame);
  assert.equal(decoded.header.requestId, 88n);
  assert.equal(decoded.frameIndex, 4);
  assert.equal(decoded.totalFrames, 25);
  assert.equal(decoded.step, 8000);
  assert.equal(decoded.timePs, 16.0);
  assert.equal(decoded.atomCount, 2);
  assert.equal(decoded.alignedToRef, true);
  assert.equal(decoded.flags, TRAJECTORY_FLAG_HAS_BOX | TRAJECTORY_FLAG_ALIGNED_TO_REF);
  assert.equal(decoded.rmsdAngstrom, 1.25);
  assert.equal(decoded.rgAngstrom, 19.5);
  assert.deepEqual(Array.from(decoded.boxAngstrom), Array.from(boxAngstrom));
  assert.deepEqual(Array.from(decoded.coords), Array.from(coords));
  assert.equal(decoded.coords.buffer, frame.buffer);

  const noBoxFrame = encodeTrajectoryFrame({
    requestId: 89n,
    frameIndex: 0,
    totalFrames: 1,
    coords,
  });
  const decodedNoBox = decodeTrajectoryFrame(noBoxFrame.buffer);
  assert.equal(decodedNoBox.boxAngstrom, null);
  assert.equal(decodedNoBox.rmsdAngstrom, null);
  assert.equal(decodedNoBox.rgAngstrom, null);
  assert.equal(decodedNoBox.alignedToRef, false);
  assert.equal(decodedNoBox.coords.buffer, noBoxFrame.buffer);
});

test('4 MiB BenchBlob round-trip verifies fast FNV-1a', () => {
  const blob = new Uint8Array(4 * 1024 * 1024);
  for (let i = 0; i < blob.length; i += 257) blob[i] = i & 0xff;
  const frame = encodeKiteFrame({
    kind: FrameKind.BenchBlob,
    requestId: 1n,
    elementCount: blob.length,
    payload: blob,
  });
  const decoded = decodeKiteFrame(frame.buffer);
  assert.equal(decoded.header.payloadLen, 4 * 1024 * 1024);
  assert.equal(decoded.header.checksumOk, true);
});

test('KiteBridge StaticFallbackTransport supports prep, autoGridBox, interactions, and docking', async () => {
  const here = path.dirname(fileURLToPath(import.meta.url));
  const fixturePath = path.resolve(here, '../../../fixtures/2HYY.pdb');
  const pdbText = fs.readFileSync(fixturePath, 'utf8');
  const prevFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    assert.ok(String(url).includes('2HYY.pdb'));
    return { ok: true, status: 200, text: async () => pdbText };
  };
  try {
    const bridge = createKiteBridge();
    assert.equal(bridge.transportKind, 'vite-static');

    const prep = await bridge.getReceptorPrep('2HYY');
    assert.equal(prep.complex_id, '2HYY');
    assert.equal(prep.protein_atoms, 2073);
    assert.equal(prep.ligand_atoms, 37);
    assert.ok(prep.water_count > 0);
    assert.ok(Array.isArray(prep.warnings) && prep.warnings.length > 0);

    const box = await bridge.autoGridBox('2HYY', 4.0);
    assert.equal(box.center.length, 3);
    assert.equal(box.size.length, 3);
    assert.ok(box.size.every((s) => s >= 12.0));

    const interactions = await bridge.analyzeInteractions('2HYY', null);
    assert.ok(interactions.length > 0);
    assert.ok(interactions.some((r) => r.kind === 'HydrogenBond'));

    const blindBox = await bridge.wholeReceptorGridBox('2HYY', 4.0);
    assert.ok(blindBox.size[0] >= box.size[0]);
    assert.ok(blindBox.size.every((s) => s >= 12.0 && s <= 200.0));

    await assert.rejects(
      () =>
        bridge.runDockingJob({
          complex_id: '2HYY',
          grid_box: box,
          num_modes: 5,
          exhaustiveness: 8,
          seed: 42,
        }),
      (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnavailableKiteBinary
    );
  } finally {
    globalThis.fetch = prevFetch;
  }
});
