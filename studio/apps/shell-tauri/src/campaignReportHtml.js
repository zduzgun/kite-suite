// SPDX-License-Identifier: Apache-2.0
// Self-contained offline HTML report builder for KITE Studio campaign output bundles.

function esc(raw) {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtNum(v, digits = 2) {
  return v !== null && v !== undefined && Number.isFinite(Number(v))
    ? Number(v).toFixed(digits)
    : '—';
}

/**
 * Generates a self-contained offline HTML report placed at `00_summary/REPORT.html`.
 * Relative links point to `../01_top1_complexes/`, `../02_ligands/`, `../04_diagrams_2d/`, and `../05_renders_3d/`.
 */
export function buildCampaignReportHtml({ report, bundleReport, generatedMedia = new Map() }) {
  const targets = Array.isArray(report?.targets) ? report.targets : [];
  const rows = Array.isArray(report?.matrix_rows) ? report.matrix_rows : [];
  const visualTargets = Array.isArray(bundleReport?.visual_targets) ? bundleReport.visual_targets : [];
  const writtenSet = new Set((bundleReport?.written_files || []).map((f) => f.rel_path));
  const title = report?.campaign_snapshot?.name || `KITE Studio Campaign · ${report?.matrix_id || ''}`;

  const headerCells = targets.map((t) => `<th class="num">${esc(t.complex_id)}</th>`).join('');
  const bodyRows = rows
    .map((r) => {
      const cells = targets
        .map((t) => {
          const c = (r.cells || []).find((x) => x.complex_id === t.complex_id);
          if (!c || c.status === 'skipped') return '<td class="num na">N/A</td>';
          if (c.status === 'failed') return '<td class="num err">ERR</td>';
          const isBest = r.best_complex_id === t.complex_id;
          return `<td class="num${isBest ? ' best' : ''}">${fmtNum(c.best_affinity_kcal, 2)}</td>`;
        })
        .join('');
      const cov =
        r.total_target_count > 0
          ? `${r.scored_target_count}/${r.total_target_count} (${Math.round(r.coverage_pct || 0)}%)`
          : '—';
      return `<tr>
        <td><strong>${esc(r.ligand_name || r.ligand_id)}</strong></td>
        <td><span class="pill">${esc(r.best_complex_id || '—')}</span></td>
        <td class="num">${r.selectivity_delta_kcal != null ? `+${fmtNum(r.selectivity_delta_kcal, 2)}` : '—'}</td>
        <td class="num">${esc(cov)}</td>
        ${cells}
      </tr>`;
    })
    .join('');

  const cardsHtml = visualTargets
    .map((vt) => {
      const media = generatedMedia.get(vt.safe_stem) || {};
      const pdbRel = `01_top1_complexes/${vt.safe_stem}_top1.pdb`;
      const sdfRel = `02_ligands/top1_sdf/${vt.safe_stem}_top1.sdf`;
      const pmlRel = `05_renders_3d/scripts/${vt.safe_stem}.pml`;
      const cxcRel = `05_renders_3d/scripts/${vt.safe_stem}.cxc`;

      const figs = [];
      if (media.molstarPng) {
        figs.push(`<figure><img src="../${esc(media.molstarPng)}" alt="Mol* 3D ${esc(vt.safe_stem)}" /><figcaption>Mol* 3D Pocket</figcaption></figure>`);
      }
      if (media.studioPng) {
        figs.push(`<figure><img src="../${esc(media.studioPng)}" alt="Studio 3D ${esc(vt.safe_stem)}" /><figcaption>Studio Path-Traced</figcaption></figure>`);
      }
      if (media.diagramSvg) {
        figs.push(`<figure><img src="../${esc(media.diagramSvg)}" alt="2D ${esc(vt.safe_stem)}" /><figcaption>2D Interactions</figcaption></figure>`);
      } else if (media.diagramPng) {
        figs.push(`<figure><img src="../${esc(media.diagramPng)}" alt="2D ${esc(vt.safe_stem)}" /><figcaption>2D Interactions</figcaption></figure>`);
      }

      const links = [];
      if (writtenSet.has(pdbRel)) links.push(`<a href="../${esc(pdbRel)}">Top-1 PDB</a>`);
      if (writtenSet.has(sdfRel)) links.push(`<a href="../${esc(sdfRel)}">Top-1 SDF</a>`);
      if (media.glb) links.push(`<a href="../${esc(media.glb)}">3D GLB</a>`);
      if (writtenSet.has(pmlRel)) links.push(`<a href="../${esc(pmlRel)}">PyMOL .pml</a>`);
      if (writtenSet.has(cxcRel)) links.push(`<a href="../${esc(cxcRel)}">ChimeraX .cxc</a>`);

      return `<article class="card">
        <div class="card-head">
          <div>
            <h3>${esc(vt.complex_id)} &times; ${esc(vt.ligand_name)}</h3>
            <div class="meta">Rank #${vt.rank_in_target} &middot; Affinity ${fmtNum(vt.affinity_kcal, 2)} kcal/mol${vt.cnn_score != null ? ` &middot; CNN ${fmtNum(vt.cnn_score, 3)}` : ''}${vt.boltz2_hybrid_pk != null ? ` &middot; Boltz-2 pK ${fmtNum(vt.boltz2_hybrid_pk, 2)}` : ''} &middot; ${vt.hbond_count || 0} H-bonds</div>
          </div>
          <div class="links">${links.join('')}</div>
        </div>
        ${figs.length ? `<div class="fig-grid">${figs.join('')}</div>` : ''}
      </article>`;
    })
    .join('');

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>${esc(title)}</title>
  <style>
    :root { --bg:#f5f7fa; --card:#ffffff; --border:#d6dde8; --text:#16202e; --muted:#5b6778; --accent:#0b63ce; --ok:#065f46; --ok-bg:#ecfdf5; --err:#991b1b; }
    * { box-sizing:border-box; }
    body { margin:0; padding:24px; background:var(--bg); color:var(--text); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
    .wrap { max-width:1240px; margin:0 auto; display:flex; flex-direction:column; gap:18px; }
    header { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px 20px; display:flex; flex-wrap:wrap; justify-content:space-between; gap:12px; align-items:center; }
    h1 { margin:0; font-size:20px; }
    h2 { margin:0 0 10px; font-size:15px; text-transform:uppercase; letter-spacing:0.04em; color:var(--muted); }
    h3 { margin:0; font-size:15px; }
    .meta { font-size:12px; color:var(--muted); font-family:ui-monospace,Consolas,monospace; margin-top:2px; }
    .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px; }
    .kpi { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
    .kpi span { display:block; font-size:11px; color:var(--muted); text-transform:uppercase; }
    .kpi strong { font-size:20px; }
    section { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; overflow-x:auto; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th, td { padding:7px 10px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }
    th { background:#f8fafc; font-weight:600; color:var(--muted); }
    .num { text-align:right; font-family:ui-monospace,Consolas,monospace; }
    .best { background:var(--ok-bg); color:var(--ok); font-weight:700; }
    .na { color:#94a3b8; }
    .err { color:var(--err); font-weight:600; }
    .pill { display:inline-block; padding:2px 7px; border-radius:999px; background:#eff6ff; color:var(--accent); font-size:11.5px; font-weight:600; font-family:ui-monospace,Consolas,monospace; }
    .gallery { display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:14px; }
    .card { border:1px solid var(--border); border-radius:10px; padding:12px; background:#fbfcfe; display:flex; flex-direction:column; gap:10px; }
    .card-head { display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap; }
    .links { display:flex; flex-wrap:wrap; gap:6px; }
    .links a { text-decoration:none; font-size:11.5px; padding:3px 8px; border-radius:6px; border:1px solid var(--border); background:var(--card); color:var(--accent); font-weight:600; }
    .links a:hover { background:#eff6ff; }
    .fig-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:8px; }
    figure { margin:0; border:1px solid var(--border); border-radius:8px; background:var(--card); overflow:hidden; }
    figure img { display:block; width:100%; height:180px; object-fit:contain; background:#ffffff; }
    figcaption { font-size:11px; color:var(--muted); text-align:center; padding:4px 6px; border-top:1px solid var(--border); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>${esc(title)}</h1>
        <div class="meta">Engine: ${esc(report?.engine_mode || '—')} &middot; Matrix: ${esc(report?.matrix_id || '—')}${report?.campaign_sha256 ? ` &middot; SHA-256: ${esc(report.campaign_sha256.slice(0, 12))}` : ''}</div>
      </div>
      <div class="links">
        ${writtenSet.has('00_summary/selectivity_matrix.csv') ? '<a href="selectivity_matrix.csv">Matrix CSV</a>' : ''}
        ${writtenSet.has('00_summary/selectivity_matrix.xlsx') ? '<a href="selectivity_matrix.xlsx">Matrix XLSX</a>' : ''}
        ${writtenSet.has('00_summary/interactions_summary.csv') ? '<a href="interactions_summary.csv">Interactions CSV</a>' : ''}
        ${writtenSet.has('00_summary/bundle_manifest.json') ? '<a href="bundle_manifest.json">Manifest JSON</a>' : ''}
      </div>
    </header>

    <div class="kpis">
      <div class="kpi"><span>Target Proteins</span><strong>${report?.total_targets ?? targets.length}</strong></div>
      <div class="kpi"><span>Unique Ligands</span><strong>${report?.total_ligands ?? rows.length}</strong></div>
      <div class="kpi"><span>Completed Pairs</span><strong>${report?.completed_pairs ?? 0} / ${report?.total_pairs ?? 0}</strong></div>
      <div class="kpi"><span>Visual Complexes</span><strong>${visualTargets.length}</strong></div>
    </div>

    <section>
      <h2>Selectivity Matrix (kcal/mol)</h2>
      <table>
        <thead>
          <tr><th>Ligand</th><th>Best Target</th><th class="num">&Delta; (kcal/mol)</th><th class="num">Coverage</th>${headerCells}</tr>
        </thead>
        <tbody>${bodyRows || '<tr><td colspan="5">No scored ligands.</td></tr>'}</tbody>
      </table>
    </section>

    ${cardsHtml ? `<section><h2>Top Docked Complexes &amp; Visual Gallery</h2><div class="gallery">${cardsHtml}</div></section>` : ''}
  </div>
</body>
</html>
`;
}
