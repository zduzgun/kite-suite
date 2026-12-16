/**
 * @file Pure light-mode scientific SVG chart renderers for Tab 5 (Affinity).
 * Zero external dependencies; works cleanly in browser DOM and Node unit tests.
 */

const PALETTE = {
  bg: '#ffffff',
  plotBg: '#f8fafc',
  border: '#d6dde8',
  grid: '#e2e8f0',
  ink: '#16202e',
  muted: '#4b5c73',
  blue: '#0b63ce',
  blueSoft: 'rgba(11, 99, 206, 0.14)',
  teal: '#0d9488',
  tealSoft: 'rgba(13, 148, 136, 0.12)',
  amber: '#d97706',
  slate: '#64748b',
  bandFill: 'rgba(13, 148, 136, 0.08)',
};

function escapeXml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function clampDim(val, fallback, min = 160) {
  const n = Number(val);
  return Number.isFinite(n) && n >= min ? Math.round(n) : fallback;
}

function fmtOpt(val, digits = 3) {
  const n = Number(val);
  return val !== null && val !== undefined && Number.isFinite(n) ? n.toFixed(digits) : '—';
}

function renderEmptySvg({ title, message, width = 380, height = 228, chartKind = 'empty' }) {
  const w = clampDim(width, 380, 220);
  const h = clampDim(height, 228, 140);
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" data-aff-chart="${escapeXml(chartKind)}">`,
    `<rect x="0" y="0" width="${w}" height="${h}" rx="6" fill="${PALETTE.bg}" stroke="${PALETTE.border}" />`,
    `<text x="14" y="22" font-family="Inter,Segoe UI,sans-serif" font-size="11.5" font-weight="600" fill="${PALETTE.ink}">${escapeXml(title)}</text>`,
    `<text x="${Math.round(w / 2)}" y="${Math.round(h / 2 + 8)}" text-anchor="middle" font-family="Inter,Segoe UI,sans-serif" font-size="11" fill="${PALETTE.muted}">${escapeXml(message)}</text>`,
    '</svg>',
  ].join('');
}

function linearTicks(minVal, maxVal, count = 4) {
  if (!(maxVal > minVal)) return [minVal];
  const out = [];
  for (let i = 0; i <= count; i++) {
    out.push(minVal + ((maxVal - minVal) * i) / count);
  }
  return out;
}

function resolvePointMetricValue(pt, method) {
  const raw = Number(pt?.[method?.method_id]);
  if (!Number.isFinite(raw)) return null;
  return method?.higher_is_better === false ? -raw : raw;
}

/**
 * Renders an interactive Predicted vs Experimental pK / score scatter plot SVG.
 */
export function renderAffinityScatterSvg(
  report,
  { methodId = null, selectedCompoundId = null, width = 380, height = 228 } = {}
) {
  const w = clampDim(width, 380, 240);
  const h = clampDim(height, 228, 160);
  const points = Array.isArray(report?.points) ? report.points : [];
  const methods = Array.isArray(report?.methods) ? report.methods : [];
  const chosenId = methodId || report?.primary_method_id || methods[0]?.method_id || 'hybrid_pk';
  const method =
    methods.find((m) => m.method_id === chosenId) ||
    methods[0] || {
      method_id: chosenId,
      label: 'Boltz-2 Hybrid pK',
      higher_is_better: true,
      unit: 'pK',
    };

  const pairs = [];
  for (const pt of points) {
    const x = Number(pt.experimental_pk);
    const y = resolvePointMetricValue(pt, method);
    if (Number.isFinite(x) && Number.isFinite(y)) {
      pairs.push({ pt, x, y });
    }
  }
  if (pairs.length === 0) {
    return renderEmptySvg({
      title: 'Predicted vs Experimental Affinity',
      message: 'Load experimental CSV/SDF bioactivities and evaluate benchmark.',
      width: w,
      height: h,
      chartKind: 'scatter',
    });
  }

  const isPkScale = method.unit === 'pK';
  let minX = Math.min(...pairs.map((p) => p.x));
  let maxX = Math.max(...pairs.map((p) => p.x));
  let minY = Math.min(...pairs.map((p) => p.y));
  let maxY = Math.max(...pairs.map((p) => p.y));
  if (isPkScale) {
    const lo = Math.floor(Math.min(minX, minY) * 2) / 2 - 0.5;
    const hi = Math.ceil(Math.max(maxX, maxY) * 2) / 2 + 0.5;
    minX = lo;
    minY = lo;
    maxX = hi;
    maxY = hi;
  } else {
    const padX = Math.max(0.25, (maxX - minX) * 0.12);
    const padY = Math.max(0.15, (maxY - minY) * 0.12);
    minX -= padX;
    maxX += padX;
    minY -= padY;
    maxY += padY;
  }

  const ml = 46;
  const mr = 14;
  const mt = 36;
  const mb = 32;
  const pw = Math.max(40, w - ml - mr);
  const ph = Math.max(40, h - mt - mb);
  const sx = (x) => ml + ((x - minX) / Math.max(1e-9, maxX - minX)) * pw;
  const sy = (y) => mt + ph - ((y - minY) / Math.max(1e-9, maxY - minY)) * ph;

  const yLabel = method.higher_is_better === false ? `-Score (${method.unit})` : method.label;
  const subStats = `ρ=${fmtOpt(method.spearman_rho, 3)}  r=${fmtOpt(method.pearson_r, 3)}${
    isPkScale ? `  RMSE=${fmtOpt(method.rmse_pk, 2)}` : ''
  }`;

  const lines = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" data-aff-chart="scatter">`,
    `<rect x="0" y="0" width="${w}" height="${h}" rx="6" fill="${PALETTE.bg}" stroke="${PALETTE.border}" />`,
    `<text x="12" y="18" font-family="Inter,Segoe UI,sans-serif" font-size="11" font-weight="600" fill="${PALETTE.ink}">${escapeXml(method.label)} vs Exp pK</text>`,
    `<text x="${w - 12}" y="18" text-anchor="end" font-family="JetBrains Mono,Consolas,monospace" font-size="10" fill="${PALETTE.blue}">${escapeXml(subStats)}</text>`,
    `<rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="${PALETTE.plotBg}" stroke="${PALETTE.grid}" />`,
  ];

  // Grid ticks
  for (const tx of linearTicks(minX, maxX, 4)) {
    const px = sx(tx);
    lines.push(
      `<line x1="${px.toFixed(1)}" y1="${mt}" x2="${px.toFixed(1)}" y2="${mt + ph}" stroke="${PALETTE.grid}" stroke-width="1" />`,
      `<text x="${px.toFixed(1)}" y="${mt + ph + 13}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9" fill="${PALETTE.muted}">${tx.toFixed(1)}</text>`
    );
  }
  for (const ty of linearTicks(minY, maxY, 4)) {
    const py = sy(ty);
    lines.push(
      `<line x1="${ml}" y1="${py.toFixed(1)}" x2="${ml + pw}" y2="${py.toFixed(1)}" stroke="${PALETTE.grid}" stroke-width="1" />`,
      `<text x="${ml - 5}" y="${(py + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="9" fill="${PALETTE.muted}">${ty.toFixed(1)}</text>`
    );
  }

  // +-1 pK accuracy band & y = x identity line on pK scales
  if (isPkScale) {
    const clipId = `aff_clip_${Math.round(w)}_${Math.round(h)}`;
    lines.push(
      `<defs><clipPath id="${clipId}"><rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" /></clipPath></defs>`,
      `<g clip-path="url(#${clipId})">`,
      `<polygon points="${sx(minX).toFixed(1)},${sy(minX + 1).toFixed(1)} ${sx(maxX).toFixed(1)},${sy(maxX + 1).toFixed(1)} ${sx(maxX).toFixed(1)},${sy(maxX - 1).toFixed(1)} ${sx(minX).toFixed(1)},${sy(minX - 1).toFixed(1)}" fill="${PALETTE.bandFill}" />`,
      `<line x1="${sx(minX).toFixed(1)}" y1="${sy(minX).toFixed(1)}" x2="${sx(maxX).toFixed(1)}" y2="${sy(maxX).toFixed(1)}" stroke="${PALETTE.teal}" stroke-width="1.2" stroke-dasharray="4 3" />`,
      '</g>'
    );
  }

  // Active cutoff vertical marker
  const cutoff = Number(report?.active_cutoff_pk);
  if (Number.isFinite(cutoff) && cutoff > minX && cutoff < maxX) {
    const cx = sx(cutoff);
    lines.push(
      `<line x1="${cx.toFixed(1)}" y1="${mt}" x2="${cx.toFixed(1)}" y2="${mt + ph}" stroke="${PALETTE.amber}" stroke-width="1" stroke-dasharray="2 3" />`
    );
  }

  // OLS regression fit line
  const slope = Number(method.ols_slope);
  const intercept = Number(method.ols_intercept);
  if (Number.isFinite(slope) && Number.isFinite(intercept)) {
    const y0 = slope * minX + intercept;
    const y1 = slope * maxX + intercept;
    lines.push(
      `<line x1="${sx(minX).toFixed(1)}" y1="${Math.max(mt, Math.min(mt + ph, sy(y0))).toFixed(1)}" x2="${sx(maxX).toFixed(1)}" y2="${Math.max(mt, Math.min(mt + ph, sy(y1))).toFixed(1)}" stroke="${PALETTE.blue}" stroke-width="1.3" stroke-opacity="0.7" />`
    );
  }

  // Points
  for (const { pt, x, y } of pairs) {
    const cx = sx(x);
    const cy = sy(y);
    const isSel =
      selectedCompoundId &&
      String(pt.compound_id || '').toLowerCase() === String(selectedCompoundId).toLowerCase();
    const fill = pt.is_active ? PALETTE.blue : PALETTE.slate;
    if (isSel) {
      lines.push(
        `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7" fill="none" stroke="${PALETTE.amber}" stroke-width="2" />`
      );
    }
    const tip = `${pt.compound_id}: Exp=${x.toFixed(2)} pK, Pred=${y.toFixed(3)}`;
    lines.push(
      `<circle class="kite-aff-pt" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isSel ? 4.5 : 3.6}" fill="${fill}" fill-opacity="0.88" stroke="#ffffff" stroke-width="1" data-compound-id="${escapeXml(pt.compound_id)}" data-ligand-id="${escapeXml(pt.ligand_id || '')}" data-run-id="${escapeXml(pt.run_id ?? '')}" data-pose-id="${escapeXml(pt.pose_id ?? '')}" style="cursor:pointer"><title>${escapeXml(tip)}</title></circle>`
    );
  }

  lines.push(
    `<text x="${ml + pw / 2}" y="${h - 6}" text-anchor="middle" font-family="Inter,Segoe UI,sans-serif" font-size="9.5" fill="${PALETTE.muted}">Experimental pK</text>`,
    `<text x="12" y="${mt + ph / 2}" transform="rotate(-90 12 ${mt + ph / 2})" text-anchor="middle" font-family="Inter,Segoe UI,sans-serif" font-size="9.5" fill="${PALETTE.muted}">${escapeXml(yLabel)}</text>`,
    '</svg>'
  );
  return lines.join('');
}

/**
 * Renders a grouped bar chart comparing Spearman rho, Pearson r, and ROC-AUC across scored methods.
 */
export function renderAffinityMethodComparisonSvg(
  report,
  { activeMethodId = null, width = 380, height = 228 } = {}
) {
  const w = clampDim(width, 380, 240);
  const h = clampDim(height, 228, 160);
  const methods = Array.isArray(report?.methods) ? report.methods : [];
  if (methods.length === 0) {
    return renderEmptySvg({
      title: 'Multi-Method Comparison',
      message: 'Validate against experimental assays to compare methods.',
      width: w,
      height: h,
      chartKind: 'comparison',
    });
  }

  const ml = 38;
  const mr = 12;
  const mt = 36;
  const mb = 44;
  const pw = Math.max(60, w - ml - mr);
  const ph = Math.max(40, h - mt - mb);
  const minVal = Math.min(
    0,
    ...methods.flatMap((m) => [m.spearman_rho ?? 0, m.pearson_r ?? 0, m.roc_auc ?? 0])
  );
  const maxVal = 1.0;
  const span = Math.max(0.25, maxVal - minVal);
  const sy = (v) => mt + ph - ((v - minVal) / span) * ph;
  const zeroY = sy(0);

  const shortName = (m) => {
    switch (m.method_id) {
      case 'hybrid_pk':
        return 'Hybrid pK';
      case 'hybrid_s_rank':
        return 'Hybrid S';
      case 'boltz2_top1_pk':
        return 'B2 Top1';
      case 'binder_probability':
        return 'P_bind';
      case 'cnn_affinity_pk':
        return '3-CNN';
      case 'native_score_kcal':
        return 'Native';
      default:
        return m.label.slice(0, 9);
    }
  };

  const lines = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" data-aff-chart="comparison">`,
    `<rect x="0" y="0" width="${w}" height="${h}" rx="6" fill="${PALETTE.bg}" stroke="${PALETTE.border}" />`,
    `<text x="12" y="18" font-family="Inter,Segoe UI,sans-serif" font-size="11" font-weight="600" fill="${PALETTE.ink}">Method Benchmark</text>`,
    `<text x="${w - 12}" y="18" text-anchor="end" font-family="Inter,Segoe UI,sans-serif" font-size="9.5" fill="${PALETTE.muted}"><tspan fill="${PALETTE.blue}">■ ρ</tspan>  <tspan fill="${PALETTE.teal}">■ r</tspan>  <tspan fill="${PALETTE.amber}">■ AUC</tspan></text>`,
    `<rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="${PALETTE.plotBg}" stroke="${PALETTE.grid}" />`,
  ];

  for (const tv of [0, 0.25, 0.5, 0.75, 1.0]) {
    if (tv < minVal - 0.05) continue;
    const py = sy(tv);
    lines.push(
      `<line x1="${ml}" y1="${py.toFixed(1)}" x2="${ml + pw}" y2="${py.toFixed(1)}" stroke="${PALETTE.grid}" stroke-width="1" />`,
      `<text x="${ml - 4}" y="${(py + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="8.5" fill="${PALETTE.muted}">${tv.toFixed(2)}</text>`
    );
  }
  if (minVal < 0) {
    lines.push(
      `<line x1="${ml}" y1="${zeroY.toFixed(1)}" x2="${ml + pw}" y2="${zeroY.toFixed(1)}" stroke="${PALETTE.ink}" stroke-opacity="0.35" stroke-width="1" />`
    );
  }

  const groupW = pw / methods.length;
  const barW = Math.max(5, Math.min(13, (groupW - 10) / 3));
  methods.forEach((m, i) => {
    const gx = ml + i * groupW + groupW / 2;
    const isActive = m.method_id === activeMethodId;
    if (isActive) {
      lines.push(
        `<rect x="${(ml + i * groupW + 2).toFixed(1)}" y="${mt + 1}" width="${(groupW - 4).toFixed(1)}" height="${ph - 2}" rx="3" fill="${PALETTE.blueSoft}" />`
      );
    }
    const vals = [
      { v: m.spearman_rho, color: PALETTE.blue, tag: 'Spearman ρ' },
      { v: m.pearson_r, color: PALETTE.teal, tag: 'Pearson r' },
      { v: m.roc_auc, color: PALETTE.amber, tag: 'ROC-AUC' },
    ];
    vals.forEach((item, bi) => {
      if (item.v === null || item.v === undefined || !Number.isFinite(Number(item.v))) return;
      const val = Math.max(minVal, Math.min(1.0, Number(item.v)));
      const yTop = val >= 0 ? sy(val) : zeroY;
      const bh = Math.max(1.5, Math.abs(sy(val) - zeroY));
      const bx = gx + (bi - 1.5) * (barW + 1.5);
      lines.push(
        `<rect class="kite-aff-method-bar" data-method-id="${escapeXml(m.method_id)}" x="${bx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="1.5" fill="${item.color}" style="cursor:pointer"><title>${escapeXml(`${m.label} ${item.tag}: ${val.toFixed(3)}`)}</title></rect>`
      );
    });
    const rmseTag = m.rmse_pk != null ? `RMSE ${Number(m.rmse_pk).toFixed(2)}` : m.unit;
    lines.push(
      `<text class="kite-aff-method-bar" data-method-id="${escapeXml(m.method_id)}" x="${gx.toFixed(1)}" y="${mt + ph + 13}" text-anchor="middle" font-family="Inter,Segoe UI,sans-serif" font-size="9" font-weight="${isActive ? '700' : '500'}" fill="${isActive ? PALETTE.blue : PALETTE.ink}" style="cursor:pointer">${escapeXml(shortName(m))}</text>`,
      `<text x="${gx.toFixed(1)}" y="${mt + ph + 25}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8" fill="${PALETTE.muted}">${escapeXml(rmseTag)}</text>`
    );
  });

  lines.push('</svg>');
  return lines.join('');
}

/**
 * Renders Dual-Head Boltz-2 ensemble head1 vs head2 agreement & 2.0 A anchor-basin telemetry SVG.
 */
export function renderDualHeadBasinSvg(
  rows,
  { selectedCompoundId = null, width = 380, height = 228 } = {}
) {
  const w = clampDim(width, 380, 240);
  const h = clampDim(height, 228, 160);
  const list = Array.isArray(rows) ? rows : [];
  const pts = [];
  for (const row of list) {
    const h1 = Number(row.head1);
    const h2 = Number(row.head2);
    if (Number.isFinite(h1) && Number.isFinite(h2)) {
      pts.push({ row, x: h1, y: h2 });
    }
  }
  if (pts.length === 0) {
    return renderEmptySvg({
      title: 'Dual-Head Ensemble & 2.0 Å Basin',
      message: 'Run Boltz-2 Affinity rescoring to inspect head1 vs head2 & anchor RMSD.',
      width: w,
      height: h,
      chartKind: 'dualhead',
    });
  }

  let lo = Math.min(...pts.map((p) => Math.min(p.x, p.y)));
  let hi = Math.max(...pts.map((p) => Math.max(p.x, p.y)));
  const pad = Math.max(0.2, (hi - lo) * 0.14);
  lo -= pad;
  hi += pad;

  const ml = 44;
  const mr = 14;
  const mt = 36;
  const mb = 32;
  const pw = Math.max(40, w - ml - mr);
  const ph = Math.max(40, h - mt - mb);
  const sx = (v) => ml + ((v - lo) / Math.max(1e-9, hi - lo)) * pw;
  const sy = (v) => mt + ph - ((v - lo) / Math.max(1e-9, hi - lo)) * ph;

  const lines = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" data-aff-chart="dualhead">`,
    `<rect x="0" y="0" width="${w}" height="${h}" rx="6" fill="${PALETTE.bg}" stroke="${PALETTE.border}" />`,
    `<text x="12" y="18" font-family="Inter,Segoe UI,sans-serif" font-size="11" font-weight="600" fill="${PALETTE.ink}">Dual-Head (head1 vs head2)</text>`,
    `<text x="${w - 12}" y="18" text-anchor="end" font-family="Inter,Segoe UI,sans-serif" font-size="9" fill="${PALETTE.muted}"><tspan fill="${PALETTE.teal}">● ≤2.0 Å Basin</tspan>  <tspan fill="${PALETTE.amber}">● &gt;2.0 Å</tspan></text>`,
    `<rect x="${ml}" y="${mt}" width="${pw}" height="${ph}" fill="${PALETTE.plotBg}" stroke="${PALETTE.grid}" />`,
  ];

  for (const t of linearTicks(lo, hi, 4)) {
    const px = sx(t);
    const py = sy(t);
    lines.push(
      `<line x1="${px.toFixed(1)}" y1="${mt}" x2="${px.toFixed(1)}" y2="${mt + ph}" stroke="${PALETTE.grid}" />`,
      `<line x1="${ml}" y1="${py.toFixed(1)}" x2="${ml + pw}" y2="${py.toFixed(1)}" stroke="${PALETTE.grid}" />`,
      `<text x="${px.toFixed(1)}" y="${mt + ph + 13}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="8.5" fill="${PALETTE.muted}">${t.toFixed(2)}</text>`,
      `<text x="${ml - 4}" y="${(py + 3).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="8.5" fill="${PALETTE.muted}">${t.toFixed(2)}</text>`
    );
  }

  lines.push(
    `<line x1="${sx(lo).toFixed(1)}" y1="${sy(lo).toFixed(1)}" x2="${sx(hi).toFixed(1)}" y2="${sy(hi).toFixed(1)}" stroke="${PALETTE.slate}" stroke-dasharray="4 3" stroke-width="1.1" />`
  );

  for (const { row, x, y } of pts) {
    const cx = sx(x);
    const cy = sy(y);
    const rmsd = row.rmsd_to_anchor_a != null ? Number(row.rmsd_to_anchor_a) : null;
    const inBasin = rmsd === null || !Number.isFinite(rmsd) ? true : rmsd <= 2.0 + 1e-4;
    const fill = inBasin ? PALETTE.teal : PALETTE.amber;
    const cid = row.compound_id || row.ligand_name || `Pose #${row.pose_id ?? 1}`;
    const isSel =
      selectedCompoundId && String(cid).toLowerCase() === String(selectedCompoundId).toLowerCase();
    if (isSel) {
      lines.push(
        `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7" fill="none" stroke="${PALETTE.blue}" stroke-width="2" />`
      );
    }
    const rmsdTxt = rmsd !== null && Number.isFinite(rmsd) ? `, Anchor Δ=${rmsd.toFixed(2)} Å` : '';
    const tip = `${cid}: head1=${x.toFixed(3)}, head2=${y.toFixed(3)}${rmsdTxt}`;
    lines.push(
      `<circle class="kite-aff-pt" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isSel ? 4.5 : 3.6}" fill="${fill}" fill-opacity="0.88" stroke="#ffffff" stroke-width="1" data-compound-id="${escapeXml(cid)}" data-ligand-id="${escapeXml(row.ligand_id || '')}" data-run-id="${escapeXml(row.run_id ?? '')}" data-pose-id="${escapeXml(row.pose_id ?? '')}" style="cursor:pointer"><title>${escapeXml(tip)}</title></circle>`
    );
  }

  lines.push(
    `<text x="${ml + pw / 2}" y="${h - 6}" text-anchor="middle" font-family="Inter,Segoe UI,sans-serif" font-size="9.5" fill="${PALETTE.muted}">head1 (log10 uM)</text>`,
    `<text x="12" y="${mt + ph / 2}" transform="rotate(-90 12 ${mt + ph / 2})" text-anchor="middle" font-family="Inter,Segoe UI,sans-serif" font-size="9.5" fill="${PALETTE.muted}">head2 (log10 uM)</text>`,
    '</svg>'
  );
  return lines.join('');
}

/**
 * Composes a combined publication SVG sheet (`1180x268`) containing all 3 Tab 5 charts.
 */
export function buildCombinedAffinitySvgSheet(report, telemetryRows, { methodId = null } = {}) {
  const s1 = renderAffinityScatterSvg(report, { methodId, width: 380, height: 248 });
  const s2 = renderAffinityMethodComparisonSvg(report, {
    activeMethodId: methodId,
    width: 380,
    height: 248,
  });
  const s3 = renderDualHeadBasinSvg(telemetryRows, { width: 380, height: 248 });
  const stripOuter = (svg) => svg.replace(/^<svg[^>]*>/, '').replace(/<\/svg>\s*$/, '');
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="272" viewBox="0 0 1180 272">`,
    `<rect x="0" y="0" width="1180" height="272" fill="#f5f7fa" />`,
    `<g transform="translate(12,12)">${stripOuter(s1)}</g>`,
    `<g transform="translate(400,12)">${stripOuter(s2)}</g>`,
    `<g transform="translate(788,12)">${stripOuter(s3)}</g>`,
    '</svg>',
  ].join('');
}
