import { access, cp, mkdir, mkdtemp, readFile, realpath, rename, rm, writeFile } from 'node:fs/promises';
import { isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { brandStudioHtml } from './web-brand.mjs';

const siteDist = fileURLToPath(new URL('./dist/', import.meta.url));
const studioDir = join(siteDist, 'studio');
const defaultSource = fileURLToPath(new URL('../../studio/apps/shell-tauri/dist/', import.meta.url));
const source = await realpath(process.argv[2] ? resolve(process.argv[2]) : defaultSource);
const pathFromSource = relative(source, studioDir);
const pathFromOutput = relative(studioDir, source);
const isWithin = (path) => !isAbsolute(path) && path !== '..' && !path.startsWith(`..${sep}`);

if (isWithin(pathFromSource) || isWithin(pathFromOutput)) {
  throw new Error('Studio build and site output must use separate directories.');
}

const html = await readFile(join(source, 'index.html'), 'utf8');
if (!html.includes('src="./assets/')) {
  throw new Error('Build KITE Studio with relative Vite assets before synchronizing it.');
}
await Promise.all(
  ['data/1HSG.pdb', 'data/3HTB.pdb', 'weights/rt_hdr_alb_nrm.tza', 'weights/rt_hdr_small.tza']
    .map((asset) => access(join(source, asset))),
);

await mkdir(siteDist, { recursive: true });
const staging = await mkdtemp(join(siteDist, '.studio-sync-'));
const next = join(staging, 'next');
const previous = join(staging, 'previous');
let hasPrevious = false;
let keepBackup = false;

try {
  await cp(source, next, { recursive: true });
  await writeFile(join(next, 'index.html'), brandStudioHtml(html));
  try {
    await rename(studioDir, previous);
    hasPrevious = true;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }

  try {
    await rename(next, studioDir);
  } catch (error) {
    if (hasPrevious) {
      keepBackup = true;
      await rename(previous, studioDir);
      keepBackup = false;
    }
    throw error;
  }
} finally {
  if (!keepBackup) await rm(staging, { recursive: true });
}

console.log(`Synchronized KITE Studio to ${studioDir}`);
