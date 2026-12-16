import { spawnSync } from 'node:child_process';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');

const TEST_FILES = [
  'packages/bridge/test/proto.test.mjs',
  'packages/bridge/test/dockingConfig.test.mjs',
  'packages/scene/test/scene.test.mjs',
  'packages/studio-pathtracer/test/studioAppearance.test.mjs',
  'packages/studio-pathtracer/test/blenderStudio.test.mjs',
  'packages/ui/test/diagram2d.test.mjs',
  'packages/ui/test/docking-ui.test.mjs',
  'packages/ui/test/copilot.test.mjs',
  'packages/ui/test/mdCharts.test.mjs',
  'packages/viewer-molstar/test/viewer.test.mjs',
  'packages/viewer-molstar/test/xtc-parity.test.mjs',
];

let passed = 0;
for (const rel of TEST_FILES) {
  console.log(`\n=== Running ${rel} ===`);
  const res = spawnSync(process.execPath, [path.join(ROOT, rel)], {
    cwd: ROOT,
    stdio: 'inherit',
  });
  if (res.status !== 0) {
    console.error(`\n[FAIL] ${rel} exited with status ${res.status ?? res.signal}`);
    process.exit(res.status ?? 1);
  }
  passed += 1;
}

console.log(`\n[PASS] All ${passed}/${TEST_FILES.length} JavaScript test suites passed.`);
