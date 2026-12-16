/**
 * @file Pure light-mode scientific SVG chart renderers for Tab 4 (MD Analysis).
 * Zero external dependencies; designed for both browser DOM and Node SVG export.
 */

const PALETTE = {
  bg: '#ffffff',
  plotBg: '#f8fafc',
  border: '#d6dde8',
  grid: '#e2e8f0',
  ink: '#16202e',
  muted: '#4b5c73',
  blue: '#0b63ce',
  blueSoft: 'rgba(11, 99, 206, 0.12)',
  teal: '#0f766e',
  tealSoft: 'rgba(15, 118, 110, 0.12)',
  amber: '#d97706',
  violet: '#7c3aed',
  cursor: '#dc2626',
};

function escapeXml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function clampDim(val, fallback, min = 120) {
  const n = Number(val);
  return Number.isFinite(n) && n >= min ? Math.round(n) : fallback;
}

function fmtNum(val, digits = 2) {
  const n = Number(val);
  if (!Number.isFinite(n)) return '0';
  return n.toFixed(digits);
}

function renderEmptyChartSvg({ title, message, width = 760, height = 188, kind = 'empty' }) {
  const w = clampDim(width, 760, 240);
  const h = clampDim(height, 188, 120);
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" data-md-chart="${escapeXml(kind)}">`,
    `<rect x="0" y="0" width="${w}" height="${h}" rx="6" fill="${PALETTE.bg}" stroke="${PALETTE.border}" />`,
    `<text x="16" y="24" font-family="Inter,Segoe UI,sans-serif" font-size="12" font-weight="600" fill="${PALETTE.ink}">${escapeXml(title)}</text>`,
    `<text x="${Math.round(w / 2)}" y="${Math.round(h / 2 + 6)}" text-anchor="middle" font-family="Inter,Segoe UI,sans-serif" font-size="12" fill="${PALETTE.muted}">${escapeXml(message)}</text>`,
    '</svg>',
  ].join('');
}

function computeTimeAxis(frames) {
  let minPs = Infinity;
  let maxPs = -Infinity;
  for (const f of frames) {
    const t = Number(f.time_ps ?? 0);
    if (Number.isFinite(t)) {
      if (t < minPs) minPs = t;
      if (t > maxPs) maxPs = t;
    }
  }
  if (!Number.isFinite(minPs)) minPs = 0;
  if (!Number.isFinite(maxPs)) maxPs = 0;
  const spanPs = Math.max(0, maxPs - minPs);
  const useNs = maxPs > 2000;
  const scale = useNs ? 0.001 : 1.0;
  const unit = useNs ? 'ns' : 'ps';
  const useFrameIndex = spanPs < 1e-6;
  return {
    unit,
    useFrameIndex,
    xValue: (f, idx) => (useFrameIndex ? idx : Number(f.time_ps ?? 0) * scale),
  };
}

function findClosestFrameSlot(frames, activeFrame) {
  if (!frames.length) return -1;
  const target = Number(activeFrame ?? 0);
  let bestSlot = 0;
  let bestDist = Infinity;
  for (let i = 0; i < frames.length; i++) {
    const fi = Number(frames[i].frame_index ?? i);
    const d = Math.abs(fi - target);
    if (d < bestDist) {
      bestDist = d;
      bestSlot = i;
    }
  }
  return bestSlot;
}

function renderTimeCursorAndHitCols({
  frames,
  xAtSlot,
  plotLeft,
  plotRight,
  plotTop,
  plotHeight,
  activeSlot,
}) {
  const parts = [];
  if (activeSlot >= 0 && activeSlot < frames.length) {
    const cx = xAtSlot(activeSlot);
    parts.push(
      `<line data-md-cursor="true" x1="${cx.toFixed(1)}" y1="${plotTop}" x2="${cx.toFixed(1)}" y2="${plotTop + plotHeight}" stroke="${PALETTE.cursor}" stroke-width="1.5" stroke-dasharray="3 2" />`
    );
  }
  const n = frames.length;
  for (let i = 0; i < n; i++) {
    const xCenter = xAtSlot(i);
    const xPrev = i === 0 ? plotLeft : (xAtSlot(i - 1) + xCenter) * 0.5;
    const xNext = i === n - 1 ? plotRight : (xCenter + xAtSlot(i + 1)) * 0.5;
    const w = Math.max(2, xNext - xPrev);
    const f = frames[i];
    const frameIdx = Number(f.frame_index ?? i);
    parts.push(
      `<rect class="kite-md-hit-col" data-md-frame="${frameIdx}" data-md-time-ps="${Number(f.time_ps ?? 0)}" data-md-cx="${xCenter.toFixed(1)}" x="${xPrev.toFixed(1)}" y="${plotTop}" width="${w.toFixed(1)}" height="${plotHeight}" fill="transparent" style="cursor:pointer"><title>Frame ${frameIdx + 1} (${fmtNum(f.time_ps ?? 0, 1)} ps)</title></rect>`
    );
  }
  return parts.join('');
}

/**
 * Moves the vertical MD time-cursor `<line data-md-cursor="true">` in place without
 * rebuilding SVG DOM or re-binding click handlers during smooth trajectory playback.
 *
 * @param {HTMLElement | null | undefined} containerEl
 * @param {number} frameIndex
 * @returns {boolean} True when an active SVG cursor line was moved in place.
 */
export function updateMdChartCursor(containerEl, frameIndex) {
  if (!containerEl?.querySelector) return false;
  const cursor = containerEl.querySelector('line[data-md-cursor="true"]');
  if (!cursor) return false;
  const target = Number(frameIndex ?? 0);
  const hits = containerEl.querySelectorAll('.kite-md-hit-col[data-md-frame][data-md-cx]');
  if (!hits || hits.length === 0) return false;
  let bestCx = null;
  let bestDist = Infinity;
  for (let i = 0; i < hits.length; i++) {
    const el = hits[i];
    const fIdx = Number(el.getAttribute('data-md-frame'));
    if (!Number.isFinite(fIdx)) continue;
    const d = Math.abs(fIdx - target);
    if (d < bestDist) {
      bestDist = d;
      bestCx = el.getAttribute('data-md-cx');
      if (d === 0) break;
    }
  }
  if (bestCx == null) return false;
  cursor.setAttribute('x1', bestCx);
  cursor.setAttribute('x2', bestCx);
  return true;
}

function buildGridLines({ plotLeft, plotRight, plotTop, plotHeight, minVal, maxVal, digits = 1, side = 'left', color = PALETTE.muted }) {
  const lines = [];
  const ticks = 4;
  const span = Math.max(1e-6, maxVal - minVal);
  for (let i = 0; i <= ticks; i++) {
    const frac = i / ticks;
    const y = plotTop + plotHeight * (1 - frac);
    const val = minVal + span * frac;
    if (side === 'left') {
      lines.push(
        `<line x1="${plotLeft}" y1="${y.toFixed(1)}" x2="${plotRight}" y2="${y.toFixed(1)}" stroke="${PALETTE.grid}" stroke-width="1" />`
      );
      lines.push(
        `<text x="${plotLeft - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="10" fill="${color}">${fmtNum(val, digits)}</text>`
      );
    } else {
      lines.push(
        `<text x="${plotRight + 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="start" font-family="JetBrains Mono,monospace" font-size="10" fill="${color}">${fmtNum(val, digits)}</text>`
      );
    }
  }
  return lines.join('');
}

/**
 * Renders Backbone RMSD and optional Ligand RMSD vs trajectory time.
 *
 * @param {object | null} report
 * @param {{ activeFrame?: number, width?: number, height?: number }} [opts]
 * @returns {string}
 */
export function renderMdRmsdChartSvg(report, opts = {}) {
  const width = clampDim(opts.width, 760, 260);
  const height = clampDim(opts.height, 188, 120);
  const frames = Array.isArray(report?.frames) ? report.frames : [];
  if (!frames.length) {
    return renderEmptyChartSvg({
      title: 'Backbone & Ligand RMSD (Å)',
      message: 'Open a trajectory and run Trajectory Analytics to plot RMSD.',
      width,
      height,
      kind: 'rmsd',
    });
  }

  const margin = { left: 48, right: 20, top: 30, bottom: 26 };
  const plotW = Math.max(80, width - margin.left - margin.right);
  const plotH = Math.max(50, height - margin.top - margin.bottom);
  const plotRight = margin.left + plotW;

  const axis = computeTimeAxis(frames);
  const xs = frames.map((f, i) => axis.xValue(f, i));
  const minX = xs[0];
  const maxX = xs[xs.length - 1];
  const spanX = Math.max(1e-6, maxX - minX);
  const xAtSlot = (i) =>
    frames.length === 1 ? margin.left + plotW * 0.5 : margin.left + ((xs[i] - minX) / spanX) * plotW;

  let maxY = 0.5;
  const bbVals = [];
  const ligVals = [];
  let hasLig = false;
  for (const f of frames) {
    const bb = Number(f.backbone_rmsd_angstrom ?? 0);
    bbVals.push(bb);
    if (bb > maxY) maxY = bb;
    if (f.ligand_rmsd_angstrom != null && Number.isFinite(Number(f.ligand_rmsd_angstrom))) {
      const lr = Number(f.ligand_rmsd_angstrom);
      ligVals.push(lr);
      hasLig = true;
      if (lr > maxY) maxY = lr;
    } else {
      ligVals.push(null);
    }
  }
  maxY = Math.ceil(maxY * 1.15 * 10) / 10;
  const yAt = (v) => margin.top + plotH - (Math.max(0, v) / maxY) * plotH;

  const bbPoints = bbVals.map((v, i) => `${xAtSlot(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
  const ligPoints = hasLig
    ? ligVals
        .map((v, i) => (v == null ? null : `${xAtSlot(i).toFixed(1)},${yAt(v).toFixed(1)}`))
        .filter(Boolean)
        .join(' ')
    : '';

  const activeSlot = findClosestFrameSlot(frames, opts.activeFrame);
  const activeCx = activeSlot >= 0 ? xAtSlot(activeSlot) : margin.left;
  const activeBbY = activeSlot >= 0 ? yAt(bbVals[activeSlot]) : margin.top;
  const activeLigVal = activeSlot >= 0 ? ligVals[activeSlot] : null;
  const xLabelEnd = axis.useFrameIndex
    ? `Frame ${frames[frames.length - 1].frame_index + 1}`
    : `${fmtNum(maxX, axis.unit === 'ns' ? 2 : 0)} ${axis.unit}`;
  const xLabelStart = axis.useFrameIndex
    ? `Frame ${frames[0].frame_index + 1}`
    : `${fmtNum(minX, axis.unit === 'ns' ? 2 : 0)} ${axis.unit}`;

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" data-md-chart="rmsd">`,
    `<rect x="0" y="0" width="${width}" height="${height}" rx="6" fill="${PALETTE.bg}" stroke="${PALETTE.border}" />`,
    `<rect x="${margin.left}" y="${margin.top}" width="${plotW}" height="${plotH}" fill="${PALETTE.plotBg}" />`,
    buildGridLines({ plotLeft: margin.left, plotRight, plotTop: margin.top, plotHeight: plotH, minVal: 0, maxVal: maxY, digits: 1 }),
    `<text x="14" y="19" font-family="Inter,Segoe UI,sans-serif" font-size="11.5" font-weight="600" fill="${PALETTE.ink}">RMSD Trajectory (Å)</text>`,
    `<text x="${plotRight}" y="19" text-anchor="end" font-family="Inter,Segoe UI,sans-serif" font-size="10.5" fill="${PALETTE.muted}"><tspan fill="${PALETTE.blue}">● Backbone</tspan>${hasLig ? `<tspan dx="10" fill="${PALETTE.amber}">● Ligand</tspan>` : ''}</text>`,
    `<polyline points="${bbPoints}" fill="none" stroke="${PALETTE.blue}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />`,
    ligPoints
      ? `<polyline points="${ligPoints}" fill="none" stroke="${PALETTE.amber}" stroke-width="1.8" stroke-dasharray="4 2" stroke-linejoin="round" stroke-linecap="round" />`
      : '',
    `<circle cx="${activeCx.toFixed(1)}" cy="${activeBbY.toFixed(1)}" r="3.5" fill="${PALETTE.blue}" stroke="#ffffff" stroke-width="1.2" />`,
    activeLigVal != null
      ? `<circle cx="${activeCx.toFixed(1)}" cy="${yAt(activeLigVal).toFixed(1)}" r="3.5" fill="${PALETTE.amber}" stroke="#ffffff" stroke-width="1.2" />`
      : '',
    `<text x="${margin.left}" y="${height - 8}" font-family="JetBrains Mono,monospace" font-size="10" fill="${PALETTE.muted}">${escapeXml(xLabelStart)}</text>`,
    `<text x="${plotRight}" y="${height - 8}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="10" fill="${PALETTE.muted}">${escapeXml(xLabelEnd)}</text>`,
    renderTimeCursorAndHitCols({
      frames,
      xAtSlot,
      plotLeft: margin.left,
      plotRight,
      plotTop: margin.top,
      plotHeight: plotH,
      activeSlot,
    }),
    '</svg>',
  ].join('');
}

/**
 * Renders per-residue C-alpha RMSF profile with binding-pocket highlights.
 *
 * @param {object | null} report
 * @param {{ selectedResKey?: string | null, width?: number, height?: number }} [opts]
 * @returns {string}
 */
export function renderMdRmsfChartSvg(report, opts = {}) {
  const width = clampDim(opts.width, 760, 260);
  const height = clampDim(opts.height, 188, 120);
  const rmsf = Array.isArray(report?.rmsf) ? report.rmsf : [];
  if (!rmsf.length) {
    return renderEmptyChartSvg({
      title: 'Per-Residue Cα RMSF (Å)',
      message: 'No Cα RMSF profile available in this MD report.',
      width,
      height,
      kind: 'rmsf',
    });
  }

  const margin = { left: 48, right: 20, top: 30, bottom: 26 };
  const plotW = Math.max(80, width - margin.left - margin.right);
  const plotH = Math.max(50, height - margin.top - margin.bottom);
  const plotRight = margin.left + plotW;

  let maxY = 0.5;
  for (const r of rmsf) {
    const v = Number(r.rmsf_angstrom ?? 0);
    if (v > maxY) maxY = v;
  }
  maxY = Math.ceil(maxY * 1.15 * 10) / 10;

  const n = rmsf.length;
  const xAt = (i) => (n === 1 ? margin.left + plotW * 0.5 : margin.left + (i / (n - 1)) * plotW);
  const yAt = (v) => margin.top + plotH - (Math.max(0, v) / maxY) * plotH;

  const points = rmsf
    .map((r, i) => `${xAt(i).toFixed(1)},${yAt(Number(r.rmsf_angstrom ?? 0)).toFixed(1)}`)
    .join(' ');
  const areaPoints = `${xAt(0).toFixed(1)},${margin.top + plotH} ${points} ${xAt(n - 1).toFixed(1)},${margin.top + plotH}`;

  const selectedKey = opts.selectedResKey ? String(opts.selectedResKey) : null;
  const pocketDots = [];
  const hitCols = [];
  for (let i = 0; i < n; i++) {
    const r = rmsf[i];
    const key = `${r.chain}:${r.res_seq}`;
    const cx = xAt(i);
    const cy = yAt(Number(r.rmsf_angstrom ?? 0));
    const isSel = selectedKey === key;
    if (r.is_pocket || isSel) {
      pocketDots.push(
        `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isSel ? '4.5' : '3'}" fill="${isSel ? PALETTE.cursor : PALETTE.amber}" stroke="#ffffff" stroke-width="1" />`
      );
    }
    const xPrev = i === 0 ? margin.left : (xAt(i - 1) + cx) * 0.5;
    const xNext = i === n - 1 ? plotRight : (cx + xAt(i + 1)) * 0.5;
    const w = Math.max(2, xNext - xPrev);
    hitCols.push(
      `<rect class="kite-md-hit-col" data-md-res="${escapeXml(key)}" data-md-chain="${escapeXml(r.chain)}" data-md-resseq="${Number(r.res_seq)}" x="${xPrev.toFixed(1)}" y="${margin.top}" width="${w.toFixed(1)}" height="${plotH}" fill="transparent" style="cursor:pointer"><title>${escapeXml(r.res_name)} ${escapeXml(key)}: ${fmtNum(r.rmsf_angstrom ?? 0, 2)} Å${r.is_pocket ? ' (Pocket)' : ''}</title></rect>`
    );
  }

  const firstLbl = `${rmsf[0].chain}:${rmsf[0].res_seq}`;
  const lastLbl = `${rmsf[n - 1].chain}:${rmsf[n - 1].res_seq}`;

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" data-md-chart="rmsf">`,
    `<rect x="0" y="0" width="${width}" height="${height}" rx="6" fill="${PALETTE.bg}" stroke="${PALETTE.border}" />`,
    `<rect x="${margin.left}" y="${margin.top}" width="${plotW}" height="${plotH}" fill="${PALETTE.plotBg}" />`,
    buildGridLines({ plotLeft: margin.left, plotRight, plotTop: margin.top, plotHeight: plotH, minVal: 0, maxVal: maxY, digits: 1 }),
    `<text x="14" y="19" font-family="Inter,Segoe UI,sans-serif" font-size="11.5" font-weight="600" fill="${PALETTE.ink}">Per-Residue Cα RMSF (Å)</text>`,
    `<text x="${plotRight}" y="19" text-anchor="end" font-family="Inter,Segoe UI,sans-serif" font-size="10.5" fill="${PALETTE.muted}"><tspan fill="${PALETTE.teal}">● All Cα</tspan><tspan dx="10" fill="${PALETTE.amber}">● Pocket 5 Å</tspan></text>`,
    `<polygon points="${areaPoints}" fill="${PALETTE.tealSoft}" />`,
    `<polyline points="${points}" fill="none" stroke="${PALETTE.teal}" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" />`,
    pocketDots.join(''),
    `<text x="${margin.left}" y="${height - 8}" font-family="JetBrains Mono,monospace" font-size="10" fill="${PALETTE.muted}">${escapeXml(firstLbl)}</text>`,
    `<text x="${plotRight}" y="${height - 8}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="10" fill="${PALETTE.muted}">${escapeXml(lastLbl)} (${n} res)</text>`,
    hitCols.join(''),
    '</svg>',
  ].join('');
}

/**
 * Renders Radius of Gyration (left axis) and Protein SASA / Buried ΔSASA (right axis).
 *
 * @param {object | null} report
 * @param {{ activeFrame?: number, width?: number, height?: number }} [opts]
 * @returns {string}
 */
export function renderMdRgSasaChartSvg(report, opts = {}) {
  const width = clampDim(opts.width, 760, 260);
  const height = clampDim(opts.height, 188, 120);
  const frames = Array.isArray(report?.frames) ? report.frames : [];
  if (!frames.length) {
    return renderEmptyChartSvg({
      title: 'Radius of Gyration & SASA',
      message: 'Open a trajectory and run Trajectory Analytics to plot Rg & SASA.',
      width,
      height,
      kind: 'rg_sasa',
    });
  }

  const sasaVals = frames.map((f) =>
    f.total_sasa_angstrom2 != null && Number.isFinite(Number(f.total_sasa_angstrom2))
      ? Number(f.total_sasa_angstrom2)
      : null
  );
  const hasSasa = sasaVals.some((v) => v != null);

  const margin = { left: 48, right: hasSasa ? 58 : 20, top: 30, bottom: 26 };
  const plotW = Math.max(80, width - margin.left - margin.right);
  const plotH = Math.max(50, height - margin.top - margin.bottom);
  const plotRight = margin.left + plotW;

  const axis = computeTimeAxis(frames);
  const xs = frames.map((f, i) => axis.xValue(f, i));
  const minX = xs[0];
  const maxX = xs[xs.length - 1];
  const spanX = Math.max(1e-6, maxX - minX);
  const xAtSlot = (i) =>
    frames.length === 1 ? margin.left + plotW * 0.5 : margin.left + ((xs[i] - minX) / spanX) * plotW;

  const rgVals = frames.map((f) => Number(f.rg_angstrom ?? 0));
  let rgMin = Math.min(...rgVals);
  let rgMax = Math.max(...rgVals);
  if (rgMax - rgMin < 0.4) {
    rgMin = Math.max(0, rgMin - 0.5);
    rgMax = rgMax + 0.5;
  } else {
    const pad = (rgMax - rgMin) * 0.15;
    rgMin = Math.max(0, rgMin - pad);
    rgMax += pad;
  }
  const yRg = (v) => margin.top + plotH - ((v - rgMin) / Math.max(1e-6, rgMax - rgMin)) * plotH;

  let sasaMin = 0;
  let sasaMax = 100;
  if (hasSasa) {
    const valid = sasaVals.filter((v) => v != null);
    sasaMin = Math.min(...valid);
    sasaMax = Math.max(...valid);
    const pad = Math.max(20, (sasaMax - sasaMin) * 0.15);
    sasaMin = Math.max(0, sasaMin - pad);
    sasaMax += pad;
  }
  const ySasa = (v) =>
    margin.top + plotH - ((v - sasaMin) / Math.max(1e-6, sasaMax - sasaMin)) * plotH;

  const rgPoints = rgVals.map((v, i) => `${xAtSlot(i).toFixed(1)},${yRg(v).toFixed(1)}`).join(' ');
  const sasaPoints = hasSasa
    ? sasaVals
        .map((v, i) => (v == null ? null : `${xAtSlot(i).toFixed(1)},${ySasa(v).toFixed(1)}`))
        .filter(Boolean)
        .join(' ')
    : '';

  const activeSlot = findClosestFrameSlot(frames, opts.activeFrame);
  const activeCx = activeSlot >= 0 ? xAtSlot(activeSlot) : margin.left;
  const xLabelEnd = axis.useFrameIndex
    ? `Frame ${frames[frames.length - 1].frame_index + 1}`
    : `${fmtNum(maxX, axis.unit === 'ns' ? 2 : 0)} ${axis.unit}`;
  const xLabelStart = axis.useFrameIndex
    ? `Frame ${frames[0].frame_index + 1}`
    : `${fmtNum(minX, axis.unit === 'ns' ? 2 : 0)} ${axis.unit}`;

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" data-md-chart="rg_sasa">`,
    `<rect x="0" y="0" width="${width}" height="${height}" rx="6" fill="${PALETTE.bg}" stroke="${PALETTE.border}" />`,
    `<rect x="${margin.left}" y="${margin.top}" width="${plotW}" height="${plotH}" fill="${PALETTE.plotBg}" />`,
    buildGridLines({ plotLeft: margin.left, plotRight, plotTop: margin.top, plotHeight: plotH, minVal: rgMin, maxVal: rgMax, digits: 2, side: 'left', color: PALETTE.blue }),
    hasSasa
      ? buildGridLines({ plotLeft: margin.left, plotRight, plotTop: margin.top, plotHeight: plotH, minVal: sasaMin, maxVal: sasaMax, digits: 0, side: 'right', color: PALETTE.violet })
      : '',
    `<text x="14" y="19" font-family="Inter,Segoe UI,sans-serif" font-size="11.5" font-weight="600" fill="${PALETTE.ink}">Radius of Gyration (Å)${hasSasa ? ' &amp; SASA (Å²)' : ''}</text>`,
    `<text x="${plotRight}" y="19" text-anchor="end" font-family="Inter,Segoe UI,sans-serif" font-size="10.5" fill="${PALETTE.muted}"><tspan fill="${PALETTE.blue}">● Rg</tspan>${hasSasa ? `<tspan dx="10" fill="${PALETTE.violet}">● SASA</tspan>` : ''}</text>`,
    `<polyline points="${rgPoints}" fill="none" stroke="${PALETTE.blue}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />`,
    sasaPoints
      ? `<polyline points="${sasaPoints}" fill="none" stroke="${PALETTE.violet}" stroke-width="1.8" stroke-dasharray="5 3" stroke-linejoin="round" stroke-linecap="round" />`
      : '',
    activeSlot >= 0
      ? `<circle cx="${activeCx.toFixed(1)}" cy="${yRg(rgVals[activeSlot]).toFixed(1)}" r="3.5" fill="${PALETTE.blue}" stroke="#ffffff" stroke-width="1.2" />`
      : '',
    activeSlot >= 0 && sasaVals[activeSlot] != null
      ? `<circle cx="${activeCx.toFixed(1)}" cy="${ySasa(sasaVals[activeSlot]).toFixed(1)}" r="3.5" fill="${PALETTE.violet}" stroke="#ffffff" stroke-width="1.2" />`
      : '',
    `<text x="${margin.left}" y="${height - 8}" font-family="JetBrains Mono,monospace" font-size="10" fill="${PALETTE.muted}">${escapeXml(xLabelStart)}</text>`,
    `<text x="${plotRight}" y="${height - 8}" text-anchor="end" font-family="JetBrains Mono,monospace" font-size="10" fill="${PALETTE.muted}">${escapeXml(xLabelEnd)}</text>`,
    renderTimeCursorAndHitCols({
      frames,
      xAtSlot,
      plotLeft: margin.left,
      plotRight,
      plotTop: margin.top,
      plotHeight: plotH,
      activeSlot,
    }),
    '</svg>',
  ].join('');
}

function parseDonorChainRes(label) {
  const m = String(label || '').match(/([A-Za-z0-9]+):(-?\d+)/);
  if (!m) return { chain: '', resSeq: null, resKey: '' };
  return { chain: m[1], resSeq: Number(m[2]), resKey: `${m[1]}:${m[2]}` };
}

/**
 * Renders top H-bond and metal donor occupancy (%) horizontal bar summary.
 *
 * @param {object | null} report
 * @param {{ width?: number, height?: number }} [opts]
 * @returns {string}
 */
export function renderMdContactsChartSvg(report, opts = {}) {
  const width = clampDim(opts.width, 760, 260);
  const height = clampDim(opts.height, 188, 120);
  const hbonds = Array.isArray(report?.hbonds) ? report.hbonds : [];
  const metals = Array.isArray(report?.metals) ? report.metals : [];

  const rows = [];
  for (const hb of hbonds.slice(0, 6)) {
    rows.push({
      kind: 'hbond',
      label: `${hb.protein_res_name} ${hb.protein_chain}:${hb.protein_res_seq}.${hb.protein_atom} ↔ ${hb.partner_label}.${hb.partner_atom}`,
      occupancy: Number(hb.occupancy_pct ?? 0),
      dist: Number(hb.mean_distance_angstrom ?? 0),
      resKey: `${hb.protein_chain}:${hb.protein_res_seq}`,
      chain: hb.protein_chain,
      resSeq: Number(hb.protein_res_seq),
    });
  }
  for (const m of metals) {
    for (const d of (m.donors || []).slice(0, 3)) {
      const parsed = parseDonorChainRes(d.donor_label);
      rows.push({
        kind: 'metal',
        label: `${m.metal_label} ↔ ${d.donor_label}.${d.donor_atom}`,
        occupancy: Number(d.occupancy_pct ?? 0),
        dist: Number(d.mean_distance_angstrom ?? 0),
        resKey: parsed.resKey,
        chain: parsed.chain,
        resSeq: parsed.resSeq,
      });
    }
  }
  rows.sort((a, b) => b.occupancy - a.occupancy);
  const visibleRows = rows.slice(0, 8);

  if (!visibleRows.length) {
    return renderEmptyChartSvg({
      title: 'H-Bond & Metal Coordination Occupancy (%)',
      message: 'No persistent polar H-bonds or metal coordination donors detected.',
      width,
      height,
      kind: 'contacts',
    });
  }

  const labelColW = Math.min(270, Math.round(width * 0.38));
  const rightPad = 76;
  const barAreaW = Math.max(80, width - labelColW - rightPad);
  const topY = 30;
  const rowH = Math.max(16, Math.floor((height - topY - 12) / visibleRows.length));

  const rowEls = visibleRows.map((row, idx) => {
    const y = topY + idx * rowH;
    const barH = Math.max(10, rowH - 5);
    const fillW = Math.max(2, (Math.max(0, Math.min(100, row.occupancy)) / 100) * barAreaW);
    const color = row.kind === 'metal' ? PALETTE.teal : PALETTE.blue;
    const attrs =
      row.resKey && Number.isFinite(row.resSeq)
        ? `data-md-res="${escapeXml(row.resKey)}" data-md-chain="${escapeXml(row.chain)}" data-md-resseq="${row.resSeq}"`
        : '';
    return [
      `<g class="kite-md-contact-row">`,
      `<text x="${labelColW - 8}" y="${(y + barH * 0.78).toFixed(1)}" text-anchor="end" font-family="Inter,Segoe UI,sans-serif" font-size="10.5" fill="${PALETTE.ink}">${escapeXml(row.label.slice(0, 36))}</text>`,
      `<rect x="${labelColW}" y="${y}" width="${barAreaW}" height="${barH}" rx="3" fill="${PALETTE.grid}" />`,
      `<rect x="${labelColW}" y="${y}" width="${fillW.toFixed(1)}" height="${barH}" rx="3" fill="${color}" />`,
      `<text x="${labelColW + barAreaW + 6}" y="${(y + barH * 0.78).toFixed(1)}" font-family="JetBrains Mono,monospace" font-size="10" fill="${PALETTE.muted}">${fmtNum(row.occupancy, 0)}% (${fmtNum(row.dist, 1)}Å)</text>`,
      attrs
        ? `<rect class="kite-md-hit-row" ${attrs} x="0" y="${y}" width="${width}" height="${rowH}" fill="transparent" style="cursor:pointer"><title>${escapeXml(row.label)} · ${fmtNum(row.occupancy, 1)}%</title></rect>`
        : '',
      '</g>',
    ].join('');
  });

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" data-md-chart="contacts">`,
    `<rect x="0" y="0" width="${width}" height="${height}" rx="6" fill="${PALETTE.bg}" stroke="${PALETTE.border}" />`,
    `<text x="14" y="19" font-family="Inter,Segoe UI,sans-serif" font-size="11.5" font-weight="600" fill="${PALETTE.ink}">H-Bond &amp; Metal Coordination Occupancy (%)</text>`,
    `<text x="${width - 14}" y="19" text-anchor="end" font-family="Inter,Segoe UI,sans-serif" font-size="10.5" fill="${PALETTE.muted}"><tspan fill="${PALETTE.blue}">■ H-Bond</tspan><tspan dx="10" fill="${PALETTE.teal}">■ Metal</tspan></text>`,
    rowEls.join(''),
    '</svg>',
  ].join('');
}
