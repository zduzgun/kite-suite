import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { parseXtc } from 'molstar/lib/mol-io/reader/xtc/parser.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../../..');

test('Rust kite-md write_xtc_frame compressed bit-stream parses cleanly in Mol* parseXtc', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kite-xtc-parity-'));
  const xtcPath = path.join(tmpDir, 'sample.xtc');

  try {
    const stdout = execFileSync(
      'cargo',
      ['run', '--quiet', '-p', 'kite-md', '--example', 'emit_sample_xtc', '--', xtcPath],
      { cwd: repoRoot, encoding: 'utf8' }
    );
    const expected = JSON.parse(stdout.trim());
    const bytes = new Uint8Array(fs.readFileSync(xtcPath));
    const parsed = await parseXtc(bytes).run();

    assert.equal(parsed.isError, false, `Mol* parseXtc failed: ${parsed.message || ''}`);
    const traj = parsed.result;
    assert.equal(traj.frames.length, expected.frames.length);
    assert.equal(traj.times.length, expected.times_ps.length);
    assert.equal(traj.boxes.length, expected.frames.length);

    for (let f = 0; f < expected.frames.length; f++) {
      assert.ok(Math.abs(traj.times[f] - expected.times_ps[f]) < 1e-4);
      for (let b = 0; b < 9; b++) {
        assert.ok(
          Math.abs(traj.boxes[f][b] - expected.box_angstrom[b]) < 1e-3,
          `Box mismatch at frame ${f}[${b}]: got ${traj.boxes[f][b]}, expected ${expected.box_angstrom[b]}`
        );
      }

      const frameCoords = traj.frames[f];
      const expCoords = expected.frames[f];
      assert.equal(frameCoords.count, expected.natoms);
      for (let a = 0; a < expected.natoms; a++) {
        const dx = Math.abs(frameCoords.x[a] - expCoords[a * 3]);
        const dy = Math.abs(frameCoords.y[a] - expCoords[a * 3 + 1]);
        const dz = Math.abs(frameCoords.z[a] - expCoords[a * 3 + 2]);
        assert.ok(
          dx < 0.02 && dy < 0.02 && dz < 0.02,
          `Coord mismatch at frame ${f} atom ${a}: d=(${dx}, ${dy}, ${dz})`
        );
      }
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
