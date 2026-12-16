import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { en, tr } from './content.mjs';
import { brandStudioHtml, organization, siteName, siteOrigin } from './web-brand.mjs';

const host = siteOrigin;
const pdb = 'https://www.rcsb.org/structure/1HSG';
const diagramPdbId = '2HYY';
const diagramFile = 'ligand-interactions-imatinib-2hyy.svg';
const profiles = [
  ['Hop', ['KITE3']],
  ['Cruise', ['QVina2', 'KITE-GA']],
  ['Soar', ['KITE3', 'QVina2', 'KITE-GA']],
  ['Apex', ['KITE3', 'QVina2', 'KITE-GA', 'GNINA']],
];
const screens = ['docking', 'analysis', 'render'];
const materials = ['obsidian', 'glass', 'jade', 'porcelain'];

function tabs(id, label, active, items, content) {
  const buttons = items.map((item, index) => `
    <button type="button" role="tab" id="${id}-tab-${index}" aria-controls="${id}-panel-${index}" aria-selected="${index === active}" tabindex="${index === active ? 0 : -1}">${item}</button>`).join('');
  const panels = items.map((_, index) => `
    <div role="tabpanel" id="${id}-panel-${index}" aria-labelledby="${id}-tab-${index}" tabindex="0"${index === active ? '' : ' hidden'}>${content(index)}</div>`).join('');
  return `<div class="tab-set ${id}" data-tabs>
    <div class="tab-list" role="tablist" aria-label="${label}">${buttons}</div>
    ${panels}
  </div>`;
}

function page(t, language) {
  const isTurkish = language === 'tr';
  const root = isTurkish ? '../' : './';
  const assets = `${root}assets`;
  const studioUrl = `${root}studio/`;
  const logo = `<img src="${assets}/kite-icon.png" width="36" height="36" alt=""><span>KITE<small>by ${organization}</small></span>`;
  return `<!doctype html>
<html lang="${language}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>${t.title}</title>
  <meta name="description" content="${t.description}">
  <meta name="theme-color" content="#0d0f13">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="${siteName}">
  <meta property="og:title" content="${t.title}">
  <meta property="og:description" content="${t.description}">
  <link rel="canonical" href="${host}/${isTurkish ? 'tr/' : ''}">
  <link rel="alternate" hreflang="en" href="${host}/">
  <link rel="alternate" hreflang="tr" href="${host}/tr/">
  <link rel="alternate" hreflang="x-default" href="${host}/">
  <link rel="icon" href="${assets}/kite-icon.png" type="image/png">
  <link rel="stylesheet" href="${assets}/site.css">
  <script src="${assets}/site.js" defer></script>
</head>
<body>
  <a class="skip" href="#main">${t.skip}</a>
  <header class="site-header" id="top">
    <div class="shell header-inner">
      <a class="brand" href="#top" aria-label="${siteName}">${logo}</a>
      <nav aria-label="${t.navLabel}">
        <a href="#engine">${t.nav[0]}</a>
        <a href="#studio">Studio</a>
        <a href="#gallery">${t.nav[1]}</a>
        <a class="nav-studio-link" href="${studioUrl}">${t.webStudio.open}</a>
      </nav>
      <div class="languages" aria-label="${t.languages}">
        <a lang="en" hreflang="en" href="${root}"${isTurkish ? '' : ' aria-current="page"'}>EN</a>
        <a lang="tr" hreflang="tr" href="${root}tr/"${isTurkish ? ' aria-current="page"' : ''}>TR</a>
      </div>
    </div>
  </header>
  <main id="main">
    <section class="hero shell" aria-labelledby="hero-title">
      <div class="hero-copy">
        <p class="eyebrow">${t.eyebrow}</p>
        <h1 id="hero-title">${t.hero[0]} <em>${t.hero[1]}</em></h1>
        <p class="lede">${t.hero[2]}</p>
        <div class="actions">
          <a class="button primary" href="${studioUrl}">${t.webStudio.open}</a>
          <a class="button quiet" href="#engine">${t.hero[3]}</a>
          <a class="button quiet" href="#studio">${t.hero[4]}</a>
        </div>
      </div>
      <figure class="hero-visual">
        <img src="${assets}/obsidian.webp" srcset="${assets}/obsidian-small.webp 760w, ${assets}/obsidian.webp 1440w" sizes="(max-width: 900px) 95vw, 65vw" width="1440" height="1080" alt="${t.hero[5]}" fetchpriority="high">
        <figcaption><span>KITE STUDIO</span><a href="${pdb}">PDB 1HSG</a></figcaption>
      </figure>
    </section>

    <section class="engine section shell" id="engine" aria-labelledby="engine-title">
      <div class="section-intro">
        <p class="eyebrow">KITE APEX</p>
        <h2 id="engine-title">${t.engine[0]}</h2>
        <p>${t.engine[1]}</p>
        <p class="engine-note">${t.engine[2]}</p>
      </div>
      <div class="engine-card">
        <h3>${t.engine[3]}</h3>
        ${tabs('profiles', t.engine[3], 3, profiles.map(([name]) => name), (index) => {
          const [name, generators] = profiles[index];
          return `<div class="profile-detail"><h4>${name}</h4><p>${t.profiles[index]}</p>
            <p class="mini-label">${t.engine[4]}</p>
            <ul class="generators">${generators.map(generator => `<li>${generator}</li>`).join('')}</ul>
            <p class="ranking">${t.engine[5]}</p></div>`;
        })}
      </div>
    </section>

    <section class="studio section" id="studio" aria-labelledby="studio-title">
      <div class="shell">
        <div class="section-intro studio-intro">
          <div>
            <p class="eyebrow">KITE STUDIO</p>
            <h2 id="studio-title">${t.studio[0]}</h2>
          </div>
          <p>${t.studio[1]}</p>
        </div>
        <div class="web-studio-intro">
          <p>${t.webStudio.description}</p>
          <a class="button primary" href="${studioUrl}">${t.webStudio.open}</a>
        </div>
        ${tabs('workbench', t.studio[2], 0, t.screens.map(row => row[0]), index => {
          const [label, description] = t.screens[index];
          return `<figure class="workbench-frame">
            <div class="window-bar"><span class="window-mark" aria-hidden="true"></span>KITE Studio <span class="window-view">${label}</span></div>
            <a href="${assets}/${screens[index]}.webp" aria-label="${t.openImage} · ${label}">
              <img src="${assets}/${screens[index]}.webp" width="1440" height="960" alt="${description}" loading="lazy" decoding="async">
            </a>
            <figcaption>${description}${screens[index] === 'analysis' ? ` <a href="#ligand-interactions">${t.diagram.title}</a>` : ''}</figcaption>
          </figure>`;
        })}
        <section class="ligand-feature" id="ligand-interactions" aria-labelledby="ligand-title">
          <div class="ligand-copy">
            <h3 id="ligand-title">${t.diagram.title}</h3>
            <p>${t.diagram.description}</p>
            <p>${t.diagram.export}</p>
          </div>
          <figure class="ligand-figure workbench-frame">
            <a href="${assets}/${diagramFile}" aria-label="${t.diagram.open}">
              <img src="${assets}/${diagramFile}" width="820" height="356" alt="${t.diagram.alt}" loading="lazy" decoding="async">
            </a>
            <figcaption>${t.diagram.example} · <a href="https://www.rcsb.org/structure/${diagramPdbId}">PDB ${diagramPdbId}</a><br>${t.diagram.direction}</figcaption>
          </figure>
        </section>
        <div class="studio-addendum">
          <h3>${t.studio[3]}</h3>
          <p>${t.studio[4]}</p>
        </div>
      </div>
    </section>

    <section class="gallery section shell" id="gallery" aria-labelledby="gallery-title">
      <div class="section-intro gallery-intro">
        <div>
          <p class="eyebrow">${t.gallery[0]}</p>
          <h2 id="gallery-title">${t.gallery[1]}</h2>
        </div>
        <p>${t.gallery[2]} <a href="${pdb}">PDB 1HSG</a></p>
      </div>
      <div class="gallery-grid">
        ${materials.map((material, i) => `<a class="art" href="${assets}/${material}.webp">
          <img src="${assets}/${material}.webp" width="1440" height="1080" alt="" loading="lazy" decoding="async">
          <span>${t.materials[i]}</span>
        </a>`).join('')}
      </div>
    </section>
    <section class="release shell" aria-labelledby="release-title">
      <div>
        <p class="eyebrow">${t.release[0]}</p>
        <h2 id="release-title">${t.release[1]}</h2>
        <p>${t.release[2]}</p>
      </div>
      <a class="button quiet" href="#top">${t.release[3]}</a>
    </section>
  </main>
  <footer class="shell site-footer">
    <a class="brand" href="#top" aria-label="${siteName}">${logo}</a>
    <p>${t.footer}</p>
    <span>© ${new Date().getUTCFullYear()} ${organization}</span>
  </footer>
</body>
</html>
`;
}

await mkdir(new URL('./dist/tr/', import.meta.url), { recursive: true });
await Promise.all([
  writeFile(new URL('./dist/index.html', import.meta.url), page(en, 'en')),
  writeFile(new URL('./dist/tr/index.html', import.meta.url), page(tr, 'tr')),
]);

const studioIndex = new URL('./dist/studio/index.html', import.meta.url);
const studioHtml = await readFile(studioIndex, 'utf8').catch((error) => {
  if (error.code === 'ENOENT') return null;
  throw error;
});
if (studioHtml) {
  const brandedHtml = brandStudioHtml(studioHtml);
  if (brandedHtml !== studioHtml) await writeFile(studioIndex, brandedHtml);
}
