import os from 'node:os';
import path from 'node:path';
import { getNextGenShots, runGalleryPipeline } from './test_blender_nextgen_lookbook.mjs';

const ROOT = path.resolve(import.meta.dirname, '..');
const RENDERS_DIR = path.join(ROOT, 'docs', 'assets', 'renders');
const SCRATCH_DIR =
  process.env.KITE_OUT_DIR || path.join(os.tmpdir(), 'kite-cover-gallery-1440');

const COVER_SPECS = [
  { id: '03_velvet_coral_gold', complex: '2HYY', file: 'blender_v3_01_2HYY_velvet_coral_gold.png' },
  { id: '04_carved_basalt_ember', complex: '2HYY', file: 'blender_v3_02_2HYY_carved_basalt_ember.png' },
  { id: '05_cryo_seaglass_copper', complex: '4DFR', file: 'blender_v3_03_4DFR_cryo_seaglass_copper.png' },
  { id: '08_3htb_velvet_coral_gold', complex: '3HTB', file: 'blender_v3_04_3HTB_velvet_coral_gold.png' },
];

async function main() {
  const onlyArg = process.argv.find((a) => a.startsWith('--only='));
  const onlySet = onlyArg
    ? new Set(onlyArg.slice('--only='.length).split(',').map((s) => s.trim()).filter(Boolean))
    : null;
  const allShots = getNextGenShots();
  const byId = new Map(allShots.map((s) => [s.id, s]));
  const targets = [];
  for (const spec of COVER_SPECS) {
    if (onlySet && !onlySet.has(spec.complex) && !onlySet.has(spec.id) && !onlySet.has(spec.file)) {
      continue;
    }
    const base = byId.get(spec.id);
    if (!base) throw new Error(`Missing lookbook shot '${spec.id}'`);
    const nextRecipe = structuredClone(base.lookRecipe);
    if (spec.complex === '2HYY' || spec.complex === '4DFR') {
      // Single-chain assemblies: ensure full surface + ribbon are visible cleanly
      if (nextRecipe?.overrides?.ProteinCartoon_B) {
        delete nextRecipe.overrides.ProteinCartoon_B;
      }
      if (nextRecipe?.components?.cartoon) {
        nextRecipe.components.cartoon.visible = true;
      }
    }
    targets.push({ ...base, complex: spec.complex, file: spec.file, lookRecipe: nextRecipe });
  }

  await runGalleryPipeline({
    targets,
    width: 1440,
    height: 1080,
    samples: 192,
    dpi: 300,
    title: 'Cycles v3.0 Cover Showcase',
    outDir: RENDERS_DIR,
    copyDirs: [SCRATCH_DIR],
    metricsPath: path.join(SCRATCH_DIR, 'metrics.json'),
  });
}

main().catch((err) => {
  console.error('COVER_GALLERY_FATAL:', err);
  process.exit(1);
});
