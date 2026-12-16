import { formatResidueLabel } from '@kite-studio/scene';

export const DEFAULT_DIAGRAM_2D_THEME_ID = 'nature-mineral';

const EXTRA_CHAIN_PALETTES = [
  { front: '#c7d2fe', fold: '#818cf8', stroke: '#3730a3', sheen: '#eef2ff', badgeTxt: '#312e81' },
  { front: '#fde68a', fold: '#d97706', stroke: '#92400e', sheen: '#fffbeb', badgeTxt: '#78350f' },
  { front: '#e2e8f0', fold: '#94a3b8', stroke: '#334155', sheen: '#f8fafc', badgeTxt: '#1e293b' },
];

export const DIAGRAM_2D_THEMES = Object.freeze({
  'nature-mineral': {
    id: 'nature-mineral',
    label: 'Nature Mineral',
    subtitle: 'Sculpted Satin · Warm White',
    paper: '#ffffff',
    legBg: '#f8fafc',
    border: '#d6dde8',
    wash0: '#f8fafc',
    text: '#16202e',
    muted: '#475569',
    chA: { front: '#99d5c9', fold: '#5fa89b', stroke: '#2d6a61', sheen: '#e6faf6', badgeTxt: '#134e4a' },
    chB: { front: '#f3c6a5', fold: '#d4936a', stroke: '#9a5b35', sheen: '#fff4eb', badgeTxt: '#7c2d12' },
    sc: '#64748b',
    outlineW: 0,
    ligMode: 'ink',
    ligC: ['#fffbeb', '#fbbf24', '#d97706', '#9a3412'],
    ligBond: { outer: '#ffffff', outerW: 5.4, core: '#9a3412', coreW: 2.3, sheen: '#fde68a', sheenShow: false, kekule: '#9a3412', fill: '#fffcf5', cSpheres: false },
    cpkO: ['#fee2e2', '#f87171', '#dc2626', '#991b1b'],
    cpkN: ['#dbeafe', '#60a5fa', '#2563eb', '#1e40af'],
    cpkS: ['#fef9c3', '#facc15', '#ca8a04', '#713f12'],
    cpkHal: ['#dcfce7', '#4ade80', '#16a34a', '#14532d'],
    cpkM: ['#f3e8ff', '#c084fc', '#9333ea', '#581c87'],
    hb: { stroke: '#0e7490', bg: '#ecfeff', txt: '#0e7490' },
    sb: { stroke: '#7c3aed', bg: '#f5f3ff', txt: '#7c3aed' },
    cp: { stroke: '#1d4ed8', bg: '#eff6ff', txt: '#1d4ed8' },
    pp: { stroke: '#0369a1', bg: '#e0f2fe', txt: '#0369a1' },
    mt: { stroke: '#9333ea', bg: '#faf5ff', txt: '#7e22ce' },
    hy: { stroke: '#65a30d', bg: '#f7fee7', txt: '#3f6212' },
    sol: { band: '#bae6fd', dash: '#38bdf8' },
  },
  'cell-botanical': {
    id: 'cell-botanical',
    label: 'Cell Botanical',
    subtitle: 'Warm Ivory · Botanical Pastel',
    paper: '#fcfbf7',
    legBg: '#f6f3eb',
    border: '#e5dfd1',
    wash0: '#f4efe2',
    text: '#1c1917',
    muted: '#57534e',
    chA: { front: '#a7d7c5', fold: '#6ea895', stroke: '#3b7361', sheen: '#eaf7f2', badgeTxt: '#1b4332' },
    chB: { front: '#f2b8c6', fold: '#ce8196', stroke: '#94445a', sheen: '#fdf0f3', badgeTxt: '#590d22' },
    sc: '#736f6a',
    outlineW: 0,
    ligMode: 'ink',
    ligC: ['#fdf8ec', '#f0cf85', '#c98a2e', '#8c5a14'],
    ligBond: { outer: '#fcfbf7', outerW: 5.4, core: '#7c4a12', coreW: 2.3, sheen: '#f8dfa8', sheenShow: false, kekule: '#7c4a12', fill: '#fdf9ef', cSpheres: false },
    cpkO: ['#ffe4e6', '#fb7185', '#e11d48', '#881337'],
    cpkN: ['#e0f2fe', '#60a5fa', '#2563eb', '#1e3a8a'],
    cpkS: ['#fef9c3', '#eab308', '#a16207', '#713f12'],
    cpkHal: ['#dcfce7', '#4ade80', '#15803d', '#14532d'],
    cpkM: ['#f5eefd', '#c084fc', '#7e22ce', '#581c87'],
    hb: { stroke: '#0d7377', bg: '#e6f4f1', txt: '#0d7377' },
    sb: { stroke: '#8b3d88', bg: '#f9ecf8', txt: '#8b3d88' },
    cp: { stroke: '#2454a6', bg: '#edf3fc', txt: '#2454a6' },
    pp: { stroke: '#0f766e', bg: '#e6f4f1', txt: '#0f766e' },
    mt: { stroke: '#7e22ce', bg: '#f5eefd', txt: '#6b21a8' },
    hy: { stroke: '#6d8f28', bg: '#f4f8e8', txt: '#3d5214' },
    sol: { band: '#cbe8f5', dash: '#3898c9' },
  },
  'science-powder': {
    id: 'science-powder',
    label: 'Science Powder',
    subtitle: 'Ink & Warm Halo',
    paper: '#ffffff',
    legBg: '#f4f7fb',
    border: '#cbd5e1',
    wash0: '#f1f5f9',
    text: '#16202e',
    muted: '#475569',
    chA: { front: '#a9c9ef', fold: '#6d99cf', stroke: '#376094', sheen: '#ebf4fe', badgeTxt: '#1e3a8a' },
    chB: { front: '#cfc0ee', fold: '#9a84cc', stroke: '#5f4a91', sheen: '#f5f2fc', badgeTxt: '#3b0764' },
    sc: '#64748b',
    outlineW: 0,
    ligMode: 'ink',
    ligC: ['#fff7ed', '#fed7aa', '#f59e0b', '#b45309'],
    ligBond: { outer: '#fde3b6', outerW: 6.4, core: '#1e293b', coreW: 2.3, sheen: '#ffffff', sheenShow: false, kekule: '#1e293b', fill: '#fffaf0', cSpheres: false },
    cpkO: ['#fee2e2', '#f87171', '#dc2626', '#991b1b'],
    cpkN: ['#dbeafe', '#60a5fa', '#2563eb', '#1e40af'],
    cpkS: ['#fef9c3', '#facc15', '#ca8a04', '#713f12'],
    cpkHal: ['#dcfce7', '#4ade80', '#16a34a', '#14532d'],
    cpkM: ['#f3e8ff', '#a855f7', '#7e22ce', '#581c87'],
    hb: { stroke: '#0b8075', bg: '#e6f7f5', txt: '#0b8075' },
    sb: { stroke: '#a21caf', bg: '#fdf4ff', txt: '#a21caf' },
    cp: { stroke: '#1d4ed8', bg: '#eff6ff', txt: '#1d4ed8' },
    pp: { stroke: '#0369a1', bg: '#e0f2fe', txt: '#0369a1' },
    mt: { stroke: '#7e22ce', bg: '#f5f3ff', txt: '#6b21a8' },
    hy: { stroke: '#a16207', bg: '#fefce8', txt: '#713f12' },
    sol: { band: '#dbeafe', dash: '#3b82f6' },
  },
  'goodsell-ink': {
    id: 'goodsell-ink',
    label: 'Goodsell Ink',
    subtitle: 'Flat Pastel · Ink Outline',
    paper: '#ffffff',
    legBg: '#f8fafc',
    border: '#cbd5e1',
    wash0: '#f1f5f9',
    text: '#1e293b',
    muted: '#475569',
    chA: { front: '#b8ddb3', fold: '#8ab886', stroke: '#263238', sheen: '#edf7eb', badgeTxt: '#1b4332' },
    chB: { front: '#fad5a5', fold: '#dfa96c', stroke: '#263238', sheen: '#fff5e6', badgeTxt: '#5c2d06' },
    sc: '#b8c5d6',
    outlineW: 1.25,
    ligMode: 'ink',
    ligC: ['#fed7aa', '#f6b868', '#f6b868', '#ea9d3e'],
    ligBond: { outer: '#ffffff', outerW: 5.4, core: '#263238', coreW: 2.3, sheen: '#ffedd5', sheenShow: false, kekule: '#263238', fill: '#fff8ef', cSpheres: false },
    cpkO: ['#fca5a5', '#f87171', '#f87171', '#dc2626'],
    cpkN: ['#93c5fd', '#60a5fa', '#60a5fa', '#2563eb'],
    cpkS: ['#fde047', '#facc15', '#eab308', '#ca8a04'],
    cpkHal: ['#86efac', '#4ade80', '#22c55e', '#15803d'],
    cpkM: ['#d8b4fe', '#c084fc', '#a855f7', '#7e22ce'],
    hb: { stroke: '#0284c7', bg: '#e0f2fe', txt: '#0284c7' },
    sb: { stroke: '#9333ea', bg: '#f3e8ff', txt: '#9333ea' },
    cp: { stroke: '#1d4ed8', bg: '#dbeafe', txt: '#1d4ed8' },
    pp: { stroke: '#0369a1', bg: '#e0f2fe', txt: '#0369a1' },
    mt: { stroke: '#7e22ce', bg: '#f3e8ff', txt: '#6b21a8' },
    hy: { stroke: '#4d7c0f', bg: '#ecfccb', txt: '#365314' },
    sol: { band: '#bae6fd', dash: '#0284c7' },
  },
  'okabe-ito': {
    id: 'okabe-ito',
    label: 'Okabe–Ito CVD',
    subtitle: 'Print & Colorblind Safe',
    paper: '#ffffff',
    legBg: '#f8fafc',
    border: '#cbd5e1',
    wash0: '#f8fafc',
    text: '#16202e',
    muted: '#475569',
    chA: { front: '#a6d8f5', fold: '#56b4e9', stroke: '#206b96', sheen: '#e9f6fd', badgeTxt: '#0c4a6e' },
    chB: { front: '#f8d59c', fold: '#e69f00', stroke: '#946200', sheen: '#fff8e6', badgeTxt: '#713f12' },
    sc: '#64748b',
    outlineW: 0,
    ligMode: 'ink',
    ligC: ['#fef3c7', '#fde68a', '#e69f00', '#946200'],
    ligBond: { outer: '#fef0c7', outerW: 6.4, core: '#16202e', coreW: 2.3, sheen: '#ffffff', sheenShow: false, kekule: '#16202e', fill: '#fffdf2', cSpheres: false },
    cpkO: ['#ffedd5', '#fb923c', '#d55e00', '#9a3412'],
    cpkN: ['#dbeafe', '#38bdf8', '#0072b2', '#075985'],
    cpkS: ['#fef9c3', '#fde047', '#ca8a04', '#713f12'],
    cpkHal: ['#dcfce7', '#4ade80', '#009e73', '#065f46'],
    cpkM: ['#fce7f3', '#f472b6', '#cc79a7', '#831843'],
    hb: { stroke: '#009e73', bg: '#e6faf3', txt: '#009e73' },
    sb: { stroke: '#9c3d75', bg: '#fbf0f6', txt: '#9c3d75' },
    cp: { stroke: '#0072b2', bg: '#e8f4fc', txt: '#0072b2' },
    pp: { stroke: '#0284c7', bg: '#e8f4fc', txt: '#0284c7' },
    mt: { stroke: '#cc79a7', bg: '#fbf0f6', txt: '#9c3d75' },
    hy: { stroke: '#b45309', bg: '#fef3c7', txt: '#78350f' },
    sol: { band: '#d6eefc', dash: '#0072b2' },
  },
});

export const DIAGRAM_2D_THEME_LIST = Object.freeze(Object.values(DIAGRAM_2D_THEMES));

export function resolveDiagram2dTheme(themeId) {
  return DIAGRAM_2D_THEMES[themeId] || DIAGRAM_2D_THEMES[DEFAULT_DIAGRAM_2D_THEME_ID];
}

function escapeXml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtNum(v) {
  return Number.isFinite(v) ? Number(v).toFixed(1) : '0.0';
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function kindToStyleKey(kind) {
  const k = String(kind || '').toLowerCase();
  if (k === 'halogen_bond' || k === 'halogenbond') return 'halogen';
  if (k === 'salt_bridge') return 'salt';
  if (k === 'disulfide') return 'disulfide';
  if (k === 'cation_pi') return 'catpi';
  if (k === 'pi_pi') return 'pipi';
  if (k === 'metal_coordination') return 'metal';
  if (k === 'hydrogen_bond') return 'hbond';
  return 'hydro';
}

function kindPalette(theme, styleKey) {
  switch (styleKey) {
    case 'halogen':
      return { stroke: '#0d9488', bg: '#ccfbf1', txt: '#0f766e', tag: 'X' };
    case 'salt':
      return { ...theme.sb, tag: '±' };
    case 'disulfide':
      return { stroke: '#d97706', bg: '#fef3c7', txt: '#92400e', tag: 'S–S' };
    case 'catpi':
      return { ...theme.cp, tag: 'π' };
    case 'pipi':
      return { ...theme.pp, tag: 'π–π' };
    case 'metal':
      return { ...theme.mt, tag: 'M' };
    case 'hbond':
      return { ...theme.hb, tag: 'H' };
    case 'water':
      return { stroke: '#0284c7', bg: '#e0f2fe', txt: '#0369a1', tag: 'W' };
    case 'hydro':
    default:
      return { ...theme.hy, tag: 'vdW' };
  }
}

function kindFullName(styleKey) {
  switch (styleKey) {
    case 'hbond':
      return 'H-Bond';
    case 'halogen':
      return 'Halogen Bond';
    case 'salt':
      return 'Salt Bridge';
    case 'metal':
      return 'Metal Coordination';
    case 'catpi':
      return 'Cation–π';
    case 'pipi':
      return 'π–π Stacking';
    case 'disulfide':
      return 'Disulfide';
    case 'water':
      return 'Water Bridge';
    default:
      return 'Hydrophobic vdW';
  }
}

function chainPalette(theme, chainIndex) {
  if (chainIndex === 0) return theme.chA;
  if (chainIndex === 1) return theme.chB;
  return EXTRA_CHAIN_PALETTES[(chainIndex - 2) % EXTRA_CHAIN_PALETTES.length];
}

function cpkGradientId(prefix, elem) {
  const e = String(elem || 'C').toUpperCase();
  if (e === 'O') return `${prefix}-co`;
  if (e === 'N') return `${prefix}-cn`;
  if (e === 'S' || e === 'P') return `${prefix}-cs`;
  if (e === 'F' || e === 'CL' || e === 'BR' || e === 'I') return `${prefix}-ch`;
  if (e === 'ZN' || e === 'MG' || e === 'FE' || e === 'MN' || e === 'CA' || e === 'CU') {
    return `${prefix}-cm`;
  }
  return `${prefix}-so`;
}

function cpkFlatColor(theme, elem) {
  const e = String(elem || 'C').toUpperCase();
  if (e === 'O') return theme.cpkO[2];
  if (e === 'N') return theme.cpkN[2];
  if (e === 'S' || e === 'P') return theme.cpkS[2];
  if (e === 'F' || e === 'CL' || e === 'BR' || e === 'I') return theme.cpkHal[2];
  if (e === 'ZN' || e === 'MG' || e === 'FE' || e === 'MN' || e === 'CA' || e === 'CU') {
    return theme.cpkM[2];
  }
  return theme.sc;
}

function radialStops(id, stops) {
  const offsets = ['0%', '40%', '84%', '100%'];
  return (
    `<radialGradient id="${id}" cx=".5" cy=".5" r=".5" fx=".33" fy=".27">` +
    stops.map((c, idx) => `<stop offset="${offsets[idx] || '100%'}" stop-color="${c}" />`).join('') +
    `</radialGradient>`
  );
}

function boxesOverlap(a, b, pad = 3) {
  return (
    a.x - pad < b.x + b.w &&
    a.x + a.w + pad > b.x &&
    a.y - pad < b.y + b.h &&
    a.y + a.h + pad > b.y
  );
}

function findBestBoxWithOverlap(candidates, placedBoxes, minX = 32, maxX = 788, minY = 16, maxY = 298) {
  let best = candidates[0];
  let bestOverlap = Infinity;
  let bestScore = Infinity;
  for (const cand of candidates) {
    const cx = clamp(cand.cx, minX + cand.w * 0.5, maxX - cand.w * 0.5);
    const cy = clamp(cand.cy, minY + cand.h * 0.5, maxY - cand.h * 0.5);
    const box = { x: cx - cand.w * 0.5, y: cy - cand.h * 0.5, w: cand.w, h: cand.h, cx, cy };
    let overlapArea = 0;
    for (const p of placedBoxes) {
      if (boxesOverlap(box, p, 3)) {
        const ox = Math.min(box.x + box.w, p.x + p.w) - Math.max(box.x, p.x);
        const oy = Math.min(box.y + box.h, p.y + p.h) - Math.max(box.y, p.y);
        overlapArea += Math.max(1, ox) * Math.max(1, oy);
      }
    }
    const score = overlapArea + (cand.penalty || 0);
    if (overlapArea === 0 && (cand.penalty || 0) === 0) {
      return { box, overlap: 0 };
    }
    if (score < bestScore) {
      bestScore = score;
      bestOverlap = overlapArea;
      best = box;
    }
  }
  return { box: best, overlap: bestOverlap };
}

function findBestBox(candidates, placedBoxes, minX = 32, maxX = 788, minY = 16, maxY = 298) {
  return findBestBoxWithOverlap(candidates, placedBoxes, minX, maxX, minY, maxY).box;
}

/**
 * Generates sculpted ChimeraX-style "Sculpted Satin" closed ribbon polygon + sheen highlight + N->C arrowhead.
 */
function buildSculptedRibbon(spinePts, pocketCenter) {
  if (!Array.isArray(spinePts) || spinePts.length === 0) {
    return null;
  }

  let pts = spinePts.map((p) => ({ x: p.x, y: p.y }));
  if (pts.length === 1) {
    const p = pts[0];
    const rx = p.x - pocketCenter.x;
    const ry = p.y - pocketCenter.y;
    const rLen = Math.hypot(rx, ry) || 1;
    const tx = -ry / rLen;
    const ty = rx / rLen;
    pts = [
      { x: clamp(p.x - tx * 28, 28, 792), y: clamp(p.y - ty * 28, 22, 298) },
      p,
      { x: clamp(p.x + tx * 28, 28, 792), y: clamp(p.y + ty * 28, 22, 298) },
    ];
  } else {
    if (pts.length === 2) {
      const a = pts[0];
      const b = pts[1];
      const midX = (a.x + b.x) * 0.5;
      const midY = (a.y + b.y) * 0.5;
      const dx = midX - pocketCenter.x;
      const dy = midY - pocketCenter.y;
      const dLen = Math.hypot(dx, dy) || 1;
      const span = Math.hypot(b.x - a.x, b.y - a.y);
      const bulge = Math.min(10, span * 0.14);
      pts.splice(1, 0, {
        x: clamp(midX + (dx / dLen) * bulge, 28, 792),
        y: clamp(midY + (dy / dLen) * bulge, 22, 298),
      });
    }
    const p0 = pts[0];
    const p1 = pts[1];
    const l0 = Math.hypot(p1.x - p0.x, p1.y - p0.y) || 1;
    pts.unshift({
      x: clamp(p0.x - ((p1.x - p0.x) / l0) * 10, 28, 792),
      y: clamp(p0.y - ((p1.y - p0.y) / l0) * 10, 22, 298),
    });
    const pn = pts[pts.length - 1];
    const pp = pts[pts.length - 2];
    const ln = Math.hypot(pn.x - pp.x, pn.y - pp.y) || 1;
    pts.push({
      x: clamp(pn.x + ((pn.x - pp.x) / ln) * 16, 28, 792),
      y: clamp(pn.y + ((pn.y - pp.y) / ln) * 16, 22, 298),
    });
  }

  // Smooth Catmull-Rom subdivision (6 samples per span)
  const samples = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(pts.length - 1, i + 2)];
    const steps = i === pts.length - 2 ? 6 : 5;
    for (let s = 0; s < steps; s++) {
      const t = s / steps;
      const t2 = t * t;
      const t3 = t2 * t;
      const x =
        0.5 *
        (2 * p1.x +
          (-p0.x + p2.x) * t +
          (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2 +
          (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3);
      const y =
        0.5 *
        (2 * p1.y +
          (-p0.y + p2.y) * t +
          (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2 +
          (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3);
      samples.push({ x: clamp(x, 22, 798), y: clamp(y, 18, 300) });
    }
  }
  const last = pts[pts.length - 1];
  samples.push({ x: clamp(last.x, 22, 798), y: clamp(last.y, 18, 300) });

  const bodyEnd = Math.max(2, samples.length - 3);
  const bodyPts = samples.slice(0, bodyEnd + 1);
  const topEdge = [];
  const botEdge = [];
  const sheenPts = [];

  for (let i = 0; i < bodyPts.length; i++) {
    const prev = bodyPts[Math.max(0, i - 1)];
    const next = bodyPts[Math.min(bodyPts.length - 1, i + 1)];
    const tx = next.x - prev.x;
    const ty = next.y - prev.y;
    const tLen = Math.hypot(tx, ty) || 1;
    const nx = -ty / tLen;
    const ny = tx / tLen;
    const hw = 1.85;
    topEdge.push({ x: bodyPts[i].x + nx * hw, y: bodyPts[i].y + ny * hw });
    botEdge.push({ x: bodyPts[i].x - nx * hw, y: bodyPts[i].y - ny * hw });
    if (i >= 1 && i <= bodyPts.length - 2) {
      sheenPts.push({ x: bodyPts[i].x + nx * 0.65, y: bodyPts[i].y + ny * 0.65 });
    }
  }

  // N-terminus folded underside bevel (first ~28% of ribbon)
  const foldCount = Math.min(bodyPts.length, Math.max(3, Math.ceil(bodyPts.length * 0.28)));
  const foldTop = [];
  const foldBot = [];
  for (let i = 0; i < foldCount; i++) {
    const prev = bodyPts[Math.max(0, i - 1)];
    const next = bodyPts[Math.min(bodyPts.length - 1, i + 1)];
    const tx = next.x - prev.x;
    const ty = next.y - prev.y;
    const tLen = Math.hypot(tx, ty) || 1;
    const nx = -ty / tLen;
    const ny = tx / tLen;
    foldTop.push({ x: bodyPts[i].x - nx * 0.7, y: bodyPts[i].y - ny * 0.7 });
    foldBot.push({ x: bodyPts[i].x - nx * 2.7, y: bodyPts[i].y - ny * 2.7 });
  }
  const foldD =
    `M ${foldTop.map((p) => `${fmtNum(p.x)} ${fmtNum(p.y)}`).join(' L ')} ` +
    `L ${foldBot.slice().reverse().map((p) => `${fmtNum(p.x)} ${fmtNum(p.y)}`).join(' L ')} Z`;

  // Arrowhead at C-terminus
  const tipStart = bodyPts[bodyPts.length - 1];
  const tipEnd = samples[samples.length - 1];
  const adx = tipEnd.x - tipStart.x;
  const ady = tipEnd.y - tipStart.y;
  const aLen = Math.hypot(adx, ady) || 1;
  const udx = adx / aLen;
  const udy = ady / aLen;
  const anx = -udy;
  const any = udx;
  const arrowBase = { x: tipStart.x + udx * 1.4, y: tipStart.y + udy * 1.4 };
  const arrowTip = { x: tipStart.x + udx * 10.5, y: tipStart.y + udy * 10.5 };
  const wingTop = { x: arrowBase.x + anx * 5.0, y: arrowBase.y + any * 5.0 };
  const wingBot = { x: arrowBase.x - anx * 5.0, y: arrowBase.y - any * 5.0 };

  const frontD =
    `M ${topEdge.map((p) => `${fmtNum(p.x)} ${fmtNum(p.y)}`).join(' L ')} ` +
    `L ${fmtNum(wingTop.x)} ${fmtNum(wingTop.y)} ` +
    `L ${fmtNum(arrowTip.x)} ${fmtNum(arrowTip.y)} ` +
    `L ${fmtNum(wingBot.x)} ${fmtNum(wingBot.y)} ` +
    `L ${botEdge.slice().reverse().map((p) => `${fmtNum(p.x)} ${fmtNum(p.y)}`).join(' L ')} Z`;

  const sheenD =
    sheenPts.length >= 2
      ? `M ${sheenPts.map((p) => `${fmtNum(p.x)} ${fmtNum(p.y)}`).join(' L ')}`
      : '';

  return { foldD, frontD, sheenD, nTerm: bodyPts[0], samples };
}

function renderLegendItemFilter(y, x, textFill, typeKey, glyphHtml, textLabel, interactive = true, textX = 24) {
  const cls = interactive ? ' class="kite-d2-leg-filter"' : '';
  const dataAttr = interactive ? ` data-filter="${typeKey}" style="cursor:pointer"` : '';
  return (
    `<g${cls}${dataAttr} transform="translate(${x},${y})">` +
    glyphHtml +
    `<text x="${textX}" y="4" font-size="12" font-weight="600" fill="${textFill}">${escapeXml(textLabel)}</text>` +
    `</g>`
  );
}

/**
 * Renders the deterministic KITE-STUDIO "Sculpted Satin" 2D Protein-Ligand Interaction SVG.
 */
export function renderInteractionDiagram2dSvg(report, options = {}) {
  const width = options.width || 820;
  const height = options.height || 356;
  const theme = resolveDiagram2dTheme(options.themeId);
  const idPrefix = String(options.idPrefix || 'kd2').replace(/[^a-zA-Z0-9_-]/g, '') || 'kd2';
  const distanceModeRaw = options.distanceMode ?? (options.showMetrics === false ? 'off' : 'polar');
  const distanceMode = ['off', 'polar', 'all'].includes(distanceModeRaw) ? distanceModeRaw : 'polar';
  const pinnedContactIds = options.pinnedContactIds instanceof Set
    ? options.pinnedContactIds
    : new Set(Array.isArray(options.pinnedContactIds) ? options.pinnedContactIds : []);
  const selectedContactId = options.selectedContactId || null;
  const showBackboneRibbon = options.showBackboneRibbon !== false;
  const showPocketLinks = options.showPocketLinks === true;
  const showSolventHalo = options.showSolventHalo === true;
  const showWaterBridges = options.showWaterBridges !== false;
  const isExport = options.isExport === true;
  const activeFilter = options.activeFilter || null;
  const selectedResidueKey = options.selectedResidueKey || null;
  const labelConfig = options.labelConfig || { format: 'title3_num' };
  const rootDims = isExport
    ? `width="${width}" height="${height}" style="background:${theme.paper};display:block;"`
    : `width="100%" style="background:${theme.paper};border:1px solid ${theme.border};border-radius:8px;height:auto;display:block;"`;

  const defs =
    `<defs>` +
    `<radialGradient id="${idPrefix}-pw" cx="48%" cy="44%" r="54%">` +
    `<stop offset="0%" stop-color="${theme.wash0}" stop-opacity="0.72" />` +
    `<stop offset="100%" stop-color="${theme.paper}" stop-opacity="0" />` +
    `</radialGradient>` +
    radialStops(`${idPrefix}-lc`, theme.ligC) +
    radialStops(`${idPrefix}-co`, theme.cpkO) +
    radialStops(`${idPrefix}-cn`, theme.cpkN) +
    radialStops(`${idPrefix}-cs`, theme.cpkS) +
    radialStops(`${idPrefix}-ch`, theme.cpkHal) +
    radialStops(`${idPrefix}-cm`, theme.cpkM) +
    `<radialGradient id="${idPrefix}-so" cx=".5" cy=".5" r=".5" fx=".34" fy=".28">` +
    `<stop offset="0%" stop-color="#f8fafc" /><stop offset="50%" stop-color="#94a3b8" /><stop offset="100%" stop-color="#475569" />` +
    `</radialGradient>` +
    `<linearGradient id="${idPrefix}-wl" x1="0" y1="0" x2="0" y2="1">` +
    `<stop offset="0%" stop-color="${theme.ligBond.core}" />` +
    `<stop offset="100%" stop-color="${theme.ligBond.core}" />` +
    `</linearGradient>` +
    `</defs>`;

  if (!report || !Array.isArray(report.ligand_atoms) || report.ligand_atoms.length === 0) {
    return (
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" font-family="Inter, 'Segoe UI', system-ui, -apple-system, sans-serif" ${rootDims} role="img" aria-label="2D Interaction Diagram">` +
      defs +
      `<rect x="0" y="0" width="${width}" height="${height}" fill="${theme.paper}" />` +
      `<text x="410" y="170" text-anchor="middle" font-size="13" font-weight="600" fill="${theme.muted}">No ligand atoms found to generate a 2D interaction diagram for this structure.</text>` +
      `</svg>`
    );
  }

  // Transform 2D Angstrom space into SVG pocket stage [66..754, 20..294] preserving 1:1 aspect ratio
  const bounds = Array.isArray(report.diagram_bounds) && report.diagram_bounds.length === 4
    ? report.diagram_bounds
    : [-6, -5, 6, 5];
  const bMinX = Number(bounds[0]) || -6;
  const bMinY = Number(bounds[1]) || -5;
  const bMaxX = Number(bounds[2]) || 6;
  const bMaxY = Number(bounds[3]) || 5;
  const bw = Math.max(4.5, bMaxX - bMinX);
  const bh = Math.max(4.5, bMaxY - bMinY);
  const scale = Math.min(680 / bw, 258 / bh);
  const bCx = (bMinX + bMaxX) * 0.5;
  const bCy = (bMinY + bMaxY) * 0.5;
  const toSvg = (x, y) => ({
    x: 410 + (Number(x) - bCx) * scale,
    y: 158 + (Number(y) - bCy) * scale,
  });

  const ligAtoms = report.ligand_atoms.map((a) => {
    const p = toSvg(a.x, a.y);
    return { ...a, sx: p.x, sy: p.y };
  });
  const ligCenter = ligAtoms.reduce(
    (acc, a) => ({ x: acc.x + a.sx / ligAtoms.length, y: acc.y + a.sy / ligAtoms.length }),
    { x: 0, y: 0 }
  );

  const residueList = Array.isArray(report.residues) ? report.residues : [];
  const uniqueChains = new Set(residueList.map((r) => r.chain).filter(Boolean));
  const isMultiChain = uniqueChains.size > 1;
  const includeChainExplicit = isMultiChain && !String(labelConfig?.format || '').startsWith('chain_');

  const resMap = new Map();
  const residues = residueList.map((r) => {
    const ca = toSvg(r.ca_x, r.ca_y);
    const tip = toSvg(r.tip_x, r.tip_y);
    const mid = { x: (ca.x + tip.x) * 0.5, y: (ca.y + tip.y) * 0.5 };
    const baseFormatted = formatResidueLabel(r, labelConfig) || `${r.res_name}${r.res_seq}`;
    const formatted = includeChainExplicit && r.chain ? `${baseFormatted} (${r.chain})` : baseFormatted;
    const scAtoms = Array.isArray(r.sidechain_atoms)
      ? r.sidechain_atoms.map((sa) => ({ ...sa, ...toSvg(sa.x, sa.y) }))
      : [];
    const scRings = Array.isArray(r.sidechain_rings) ? r.sidechain_rings : [];
    const item = { ...r, ca, mid, tip, formatted, scAtoms, scRings };
    resMap.set(r.key, item);
    return item;
  });

  const contacts = Array.isArray(report.contacts) ? report.contacts : [];
  const waterBridgesRaw = showWaterBridges && Array.isArray(report.water_bridges) ? report.water_bridges : [];
  const placedBoxes = [];
  for (const a of ligAtoms) {
    const isHetero = String(a.elem || 'C').toUpperCase() !== 'C' || Boolean(String(a.label || '').trim());
    placedBoxes.push(
      isHetero
        ? { x: a.sx - 13, y: a.sy - 11, w: 26, h: 22 }
        : { x: a.sx - 9, y: a.sy - 9, w: 18, h: 18 }
    );
  }
  for (const b of Array.isArray(report.ligand_bonds) ? report.ligand_bonds : []) {
    const a1 = ligAtoms[b.a];
    const a2 = ligAtoms[b.b];
    if (a1 && a2) {
      const mx = (a1.sx + a2.sx) * 0.5;
      const my = (a1.sy + a2.sy) * 0.5;
      placedBoxes.push({ x: mx - 8, y: my - 8, w: 16, h: 16 });
    }
  }
  for (const ring of Array.isArray(report.ligand_rings) ? report.ligand_rings : []) {
    const rc = toSvg(ring.cx, ring.cy);
    placedBoxes.push({ x: rc.x - 11, y: rc.y - 11, w: 22, h: 22 });
  }
  for (const r of residues) {
    placedBoxes.push({ x: r.ca.x - 7, y: r.ca.y - 7, w: 14, h: 14 });
    placedBoxes.push({ x: r.tip.x - 7, y: r.tip.y - 7, w: 14, h: 14 });
    for (const sa of r.scAtoms) {
      const hasLbl = Boolean(String(sa.label || '').trim());
      placedBoxes.push({
        x: sa.x - (hasLbl ? 14 : 7),
        y: sa.y - (hasLbl ? 9 : 7),
        w: hasLbl ? 28 : 14,
        h: hasLbl ? 18 : 14,
      });
    }
    for (const sr of r.scRings) {
      const src = toSvg(sr.cx, sr.cy);
      const srw = Math.max(18, (sr.radius || 0.72) * scale * 1.35);
      placedBoxes.push({ x: src.x - srw * 0.5, y: src.y - srw * 0.5, w: srw, h: srw });
    }
  }
  const waterBridges = waterBridgesRaw.map((wb) => {
    const pos = toSvg(wb.x, wb.y);
    placedBoxes.push({ x: pos.x - 14, y: pos.y - 14, w: 28, h: 28 });
    return { ...wb, pos };
  });

  // Track strictly rendered interaction types for auto-pruned legend
  const presentTypes = new Set();

  // 1. Solvent Exposure Arcs (only when enabled, tightened threshold >= 0.52)
  const solventEls = [];
  if (showSolventHalo) {
    for (const a of ligAtoms) {
      if (Number(a.solvent_exposure) >= 0.52) {
        presentTypes.add('solvent');
        const ox = a.sx - ligCenter.x;
        const oy = a.sy - ligCenter.y;
        const ang = Math.atan2(oy, ox);
        const rArc = 14;
        const x1 = a.sx + Math.cos(ang - 0.85) * rArc;
        const y1 = a.sy + Math.sin(ang - 0.85) * rArc;
        const x2 = a.sx + Math.cos(ang + 0.85) * rArc;
        const y2 = a.sy + Math.sin(ang + 0.85) * rArc;
        const d = `M ${fmtNum(x1)} ${fmtNum(y1)} A ${rArc} ${rArc} 0 0 1 ${fmtNum(x2)} ${fmtNum(y2)}`;
        solventEls.push(
          `<g class="kite-d2-itype" data-itype="solvent" opacity="${activeFilter && activeFilter !== 'solvent' ? '0.16' : '1'}">` +
          `<path d="${d}" fill="none" stroke="${theme.sol.band}" stroke-width="9" stroke-linecap="round" opacity="0.62" />` +
          `<path d="${d}" fill="none" stroke="${theme.sol.dash}" stroke-width="1.4" stroke-dasharray="3 3" stroke-linecap="round" opacity="0.82" />` +
          `</g>`
        );
      }
    }
  }

  // 2. Backbone ribbons follow the residue order supplied by each report segment.
  const ribbonEls = [];
  const chainColorMap = new Map();
  const segments = Array.isArray(report.ribbon_segments) ? report.ribbon_segments : [];
  for (const seg of segments) {
    const pal = chainPalette(theme, seg.chain_index || 0);
    chainColorMap.set(seg.chain, pal);
    if (!showBackboneRibbon) continue;
    const points = (seg.residue_keys || []).map((key) => resMap.get(key)?.ca).filter(Boolean);
    if (points.length < 2) continue;
    const rib = buildSculptedRibbon(points, ligCenter);
    if (!rib) continue;
    ribbonEls.push(
      `<g class="kite-d2-ribbon" data-chain="${escapeXml(seg.chain)}" opacity="0.78">` +
      `<path d="${rib.foldD}" fill="${pal.fold}" stroke="${pal.stroke}" stroke-width="0.65" />` +
      `<path d="${rib.frontD}" fill="${pal.front}" stroke="${pal.stroke}" stroke-width="0.9" />` +
      (rib.sheenD
        ? `<path d="${rib.sheenD}" fill="none" stroke="${pal.sheen}" stroke-width="0.95" stroke-opacity="0.82" stroke-linecap="round" />`
        : '') +
      `</g>`
    );
    for (let si = 0; si < rib.samples.length; si += 2) {
      const sp = rib.samples[si];
      placedBoxes.push({ x: sp.x - 6, y: sp.y - 6, w: 12, h: 12 });
    }
  }

  // 3. Pocket Residue Sidechains, Labels, and Interaction Edges
  const contactsByRes = new Map();
  for (const c of contacts) {
    if (!contactsByRes.has(c.residue_key)) contactsByRes.set(c.residue_key, []);
    contactsByRes.get(c.residue_key).push(c);
  }

  const contactLayerEls = [];
  const waterLayerEls = [];
  const residueEls = [];
  const pillOverlayEls = [];
  const pendingContactDraws = [];

  // Pass 3a: Place all pocket residue R-group skeletons & pills cleanly into placedBoxes first
  for (const r of residues) {
    const resContacts = contactsByRes.get(r.key) || [];
    const primary = resContacts[0];
    const primaryStyle = primary ? kindToStyleKey(primary.kind) : 'hydro';
    const isDimmed = activeFilter && !resContacts.some((c) => kindToStyleKey(c.kind) === activeFilter);
    const isSelected = selectedResidueKey === r.key;

    const segMatch = segments.find((s) => s.chain === r.chain);
    const chPal = chainPalette(theme, segMatch ? segMatch.chain_index : 0);

    const outDx = r.ca.x - ligCenter.x;
    const outDy = r.ca.y - ligCenter.y;
    const outLen = Math.hypot(outDx, outDy) || 1;
    const ux = outDx / outLen;
    const uy = outDy / outLen;
    const tx = -uy;
    const ty = ux;
    const pillW = Math.max(54, r.formatted.length * 7.8 + 16);
    const pillH = 22;
    const labelCandidates = [
      { cx: r.ca.x + ux * 24, cy: r.ca.y + uy * 24, w: pillW, h: pillH, penalty: 0 },
      { cx: r.ca.x + ux * 34, cy: r.ca.y + uy * 34, w: pillW, h: pillH, penalty: 1 },
      { cx: r.ca.x + ux * 24 + tx * 28, cy: r.ca.y + uy * 24 + ty * 28, w: pillW, h: pillH, penalty: 3 },
      { cx: r.ca.x + ux * 24 - tx * 28, cy: r.ca.y + uy * 24 - ty * 28, w: pillW, h: pillH, penalty: 3 },
      { cx: r.ca.x + ux * 42, cy: r.ca.y + uy * 42, w: pillW, h: pillH, penalty: 5 },
      { cx: r.ca.x + ux * 32 + tx * 36, cy: r.ca.y + uy * 32 + ty * 36, w: pillW, h: pillH, penalty: 6 },
      { cx: r.ca.x + ux * 32 - tx * 36, cy: r.ca.y + uy * 32 - ty * 36, w: pillW, h: pillH, penalty: 6 },
    ];
    const resBox = findBestBox(labelCandidates, placedBoxes, 30, width - 30, 14, 300);
    placedBoxes.push(resBox);

    const elbow = {
      x: r.mid.x + tx * (r.res_seq % 2 === 0 ? 5 : -5),
      y: r.mid.y + ty * (r.res_seq % 2 === 0 ? 5 : -5),
    };
    const scPath = `M ${fmtNum(r.ca.x)} ${fmtNum(r.ca.y)} Q ${fmtNum(elbow.x)} ${fmtNum(elbow.y)} ${fmtNum(r.tip.x)} ${fmtNum(r.tip.y)}`;
    const scColor = r.is_backbone_contact ? chPal.stroke : theme.sc;
    const tipFill =
      r.res_class === 'metal' || ['O', 'N', 'S', 'ZN', 'MG', 'FE', 'CA'].includes(String(r.tip_elem || '').toUpperCase())
        ? `url(#${cpkGradientId(idPrefix, r.tip_elem || 'C')})`
        : `url(#${idPrefix}-so)`;

    for (const c of resContacts) {
      pendingContactDraws.push({ r, c, chPal, isDimmed });
    }

    const resSummary = `${r.formatted} · ${primary ? kindFullName(primaryStyle) : 'Contact'} ${Number(r.min_distance_angstrom || 0).toFixed(2)} Å`;
    const targetAtomIdx = primary?.ligand_atom_index ?? '';

    let sidechainGeometryHtml = '';
    const hasSidechainLattice = Array.isArray(r.sidechain_bonds) && r.sidechain_bonds.length > 0 && r.scAtoms.length > 0;
    if (hasSidechainLattice) {
      const scRingParts = [];
      for (const sr of r.scRings) {
        const spts = (sr.atom_indices || []).map((i) => r.scAtoms[i]).filter(Boolean);
        if (spts.length >= 3) {
          scRingParts.push(
            `<polygon points="${spts.map((p) => `${fmtNum(p.x)},${fmtNum(p.y)}`).join(' ')}" fill="${chPal.sheen}" fill-opacity="0.72" stroke="none" />`
          );
          if (sr.is_aromatic && spts.length >= 5) {
            const src = toSvg(sr.cx, sr.cy);
            const srad = Math.max(5.5, Math.min(14, (sr.radius || 0.72) * scale * 0.56));
            scRingParts.push(
              `<circle cx="${fmtNum(src.x)}" cy="${fmtNum(src.y)}" r="${fmtNum(srad)}" fill="none" stroke="${theme.sc}" stroke-width="1.2" stroke-dasharray="2.5 2" opacity="0.85" />`
            );
          }
        }
      }

      const scContourParts = [];
      const scBondParts = [];
      for (const sb of r.sidechain_bonds) {
        const a1 = r.scAtoms[sb.a];
        const a2 = r.scAtoms[sb.b];
        if (!a1 || !a2) continue;
        const dx = a2.x - a1.x;
        const dy = a2.y - a1.y;
        const blen = Math.hypot(dx, dy) || 1;
        const nx = -dy / blen;
        const ny = dx / blen;
        if (theme.outlineW > 0) {
          scContourParts.push(
            `<line x1="${fmtNum(a1.x)}" y1="${fmtNum(a1.y)}" x2="${fmtNum(a2.x)}" y2="${fmtNum(a2.y)}" stroke="#263238" stroke-width="4.2" stroke-linecap="round" />`
          );
        }
        if (sb.order === 'double' || sb.order === 'triple') {
          scBondParts.push(
            `<line x1="${fmtNum(a1.x + nx * 1.75)}" y1="${fmtNum(a1.y + ny * 1.75)}" x2="${fmtNum(a2.x + nx * 1.75)}" y2="${fmtNum(a2.y + ny * 1.75)}" stroke="${theme.sc}" stroke-width="1.75" stroke-linecap="round" />` +
            `<line x1="${fmtNum(a1.x - nx * 1.75)}" y1="${fmtNum(a1.y - ny * 1.75)}" x2="${fmtNum(a2.x - nx * 1.75)}" y2="${fmtNum(a2.y - ny * 1.75)}" stroke="${theme.sc}" stroke-width="1.75" stroke-linecap="round" />`
          );
        } else {
          scBondParts.push(
            `<line x1="${fmtNum(a1.x)}" y1="${fmtNum(a1.y)}" x2="${fmtNum(a2.x)}" y2="${fmtNum(a2.y)}" stroke="${theme.sc}" stroke-width="2.5" stroke-linecap="round" />`
          );
        }
      }

      const scLabelParts = [];
      for (const sa of r.scAtoms) {
        const lbl = String(sa.label || '').trim();
        if (!lbl) continue;
        const elem = String(sa.elem || 'C').toUpperCase();
        const clr = elem === 'C' ? theme.muted : cpkFlatColor(theme, elem);
        scLabelParts.push(
          `<text x="${fmtNum(sa.x)}" y="${fmtNum(sa.y + 4)}" text-anchor="middle" font-size="12" font-weight="${elem === 'C' ? '600' : '700'}" fill="${clr}" paint-order="stroke" stroke="${theme.paper}" stroke-width="4" stroke-linejoin="round">${escapeXml(lbl)}</text>`
        );
      }

      sidechainGeometryHtml = scRingParts.join('') + scContourParts.join('') + scBondParts.join('') + scLabelParts.join('');
    } else {
      const tipBall =
        r.tip_label && (r.res_class === 'metal' || r.tip_elem === 'O' || r.tip_elem === 'N' || r.tip_elem === 'S')
          ? `<circle cx="${fmtNum(r.tip.x)}" cy="${fmtNum(r.tip.y)}" r="8.2" fill="${tipFill}" stroke="#263238" stroke-width="${theme.outlineW}" />` +
            `<text x="${fmtNum(r.tip.x)}" y="${fmtNum(r.tip.y + 4)}" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">${escapeXml(r.tip_elem)}</text>`
          : `<circle cx="${fmtNum(r.tip.x)}" cy="${fmtNum(r.tip.y)}" r="4.6" fill="url(#${idPrefix}-so)" stroke="#263238" stroke-width="${theme.outlineW}" />`;
      sidechainGeometryHtml =
        (r.scAtoms.length !== 1
          ? (theme.outlineW > 0
              ? `<path d="${scPath}" fill="none" stroke="#263238" stroke-width="6" stroke-linecap="round" />`
              : '') +
            `<path d="${scPath}" fill="none" stroke="${scColor}" stroke-width="4" stroke-linecap="round" />`
          : '') +
        tipBall;
    }

    const selRing = isSelected
      ? `<rect x="${fmtNum(-pillW * 0.5 - 3)}" y="-14" width="${fmtNum(pillW + 6)}" height="28" rx="14" fill="none" stroke="#0b63ce" stroke-width="2" />`
      : '';

    const caStroke = showBackboneRibbon ? chPal.stroke : theme.sc;
    const caFill = showBackboneRibbon ? chPal.front : '#e2e8f0';
    residueEls.push(
      `<g class="kite-d2-res-node" data-res-key="${escapeXml(r.key)}" data-chain="${escapeXml(r.chain)}" data-res-seq="${r.res_seq}" data-res-name="${escapeXml(r.res_name)}" data-res-label="${escapeXml(resSummary)}" data-atom-idx="${targetAtomIdx}" data-itype="${primaryStyle}" style="cursor:pointer" opacity="${isDimmed ? '0.18' : '1'}">` +
      sidechainGeometryHtml +
      `<circle cx="${fmtNum(r.ca.x)}" cy="${fmtNum(r.ca.y)}" r="3.4" fill="${caFill}" stroke="${caStroke}" stroke-width="1.0" />` +
      `<g transform="translate(${fmtNum(resBox.cx)},${fmtNum(resBox.cy)})">` +
      selRing +
      `<rect x="${fmtNum(-pillW * 0.5)}" y="-11" width="${fmtNum(pillW)}" height="22" rx="11" fill="#ffffff" stroke="${isSelected ? '#0b63ce' : caStroke}" stroke-width="${isSelected ? '2' : '1.3'}" />` +
      `<text y="4" text-anchor="middle" font-size="12" font-weight="700" fill="${theme.text}">${escapeXml(r.formatted)}</text>` +
      `</g>` +
      `</g>`
    );
  }

  // Place structural water external protein-bridge labels before distance numbers so nothing collides
  const waterMetaList = [];
  for (const wb of waterBridges) {
    presentTypes.add('water');
    const wPos = wb.pos;
    const wPal = kindPalette(theme, 'water');
    const extLinks = (wb.protein_contacts || []).filter((pc) => !resMap.has(pc.residue_key));
    let extBox = null;
    let extText = '';
    if (extLinks.length > 0) {
      const grouped = [];
      const groupIdx = new Map();
      for (const pc of extLinks) {
        const base = formatResidueLabel({ chain: pc.chain, res_seq: pc.res_seq, res_name: pc.res_name, code1: '' }, labelConfig);
        const key = `${base}#${pc.res_seq}`;
        let entry = groupIdx.get(key);
        if (!entry) {
          entry = { base, chains: [] };
          groupIdx.set(key, entry);
          grouped.push(entry);
        }
        const ch = pc.chain ? String(pc.chain).trim() : '';
        if (ch && !entry.chains.includes(ch)) entry.chains.push(ch);
      }
      extText = grouped
        .slice(0, 2)
        .map((g) => {
          const chains = g.chains.slice().sort();
          return includeChainExplicit && chains.length > 0 ? `${g.base} (${chains.join(', ')})` : g.base;
        })
        .join(' · ');
      const ew = Math.max(58, extText.length * 6.8 + 16);
      const eh = 20;
      const baseAng = Math.atan2(wPos.y - ligCenter.y, wPos.x - ligCenter.x);
      const extCands = [];
      for (const degOff of [0, 22, -22, 45, -45, 70, -70, 95, -95, 120, -120]) {
        const ang = baseAng + (degOff * Math.PI) / 180;
        const ux = Math.cos(ang);
        const uy = Math.sin(ang);
        const dClearX = (ew * 0.5 + 22) / Math.max(Math.abs(ux), 1e-3);
        const dClearY = (eh * 0.5 + 22) / Math.max(Math.abs(uy), 1e-3);
        const dMin = Math.min(dClearX, dClearY);
        const angPen = Math.abs(degOff) * 0.08;
        for (const [stepIdx, extra] of [0, 14, 28, 44].entries()) {
          const d = dMin + extra;
          extCands.push({
            cx: wPos.x + ux * d,
            cy: wPos.y + uy * d,
            w: ew,
            h: eh,
            penalty: angPen + stepIdx * 1.5,
          });
        }
      }
      extBox = findBestBox(extCands, placedBoxes, 16, width - 16, 12, 302);
      placedBoxes.push(extBox);
    }
    waterMetaList.push({ wb, wPos, wPal, extBox, extText });
  }

  // Pass 3b: Render all clickable contacts & frameless zero-overlap distance numbers
  for (const { r, c, isDimmed } of pendingContactDraws) {
    const styleKey = kindToStyleKey(c.kind);
    presentTypes.add(styleKey);
    const pal = kindPalette(theme, styleKey);
    const tgt = toSvg(c.target_x, c.target_y);
    const matchedScAtom = r.scAtoms.find(
      (sa) => String(sa.name || '').toUpperCase() === String(c.protein_atom || '').toUpperCase()
    );
    const startPt = matchedScAtom
      ? { x: matchedScAtom.x, y: matchedScAtom.y }
      : ['N', 'CA', 'C', 'O', 'OXT'].includes(String(c.protein_atom || '').toUpperCase())
        ? r.ca
        : r.tip;
    const cdx = tgt.x - startPt.x;
    const cdy = tgt.y - startPt.y;
    const cDist = Math.hypot(cdx, cdy) || 1;
    const cux = cdx / cDist;
    const cuy = cdy / cDist;
    const cnx = -cuy;
    const cny = cux;

    const sOff = cDist > 26 ? 9 : 4;
    const eOff = styleKey === 'catpi' || styleKey === 'pipi' ? 7 : cDist > 26 ? 11 : 5;
    const pStart = { x: startPt.x + cux * sOff, y: startPt.y + cuy * sOff };
    const pEnd = { x: tgt.x - cux * eOff, y: tgt.y - cuy * eOff };

    const cid = String(c.id || `${r.key}_${c.protein_atom}_${c.ligand_atom}`);
    const isContactSelected = selectedContactId === cid;
    const isPinned = pinnedContactIds.has(cid);
    const p3dStr = Array.isArray(c.protein_coords_3d) && c.protein_coords_3d.length === 3
      ? c.protein_coords_3d.map((v) => Number(v).toFixed(3)).join(',')
      : '';
    const l3dStr = Array.isArray(c.ligand_coords_3d) && c.ligand_coords_3d.length === 3
      ? c.ligand_coords_3d.map((v) => Number(v).toFixed(3)).join(',')
      : '';
    const dist2 = Number(c.distance_angstrom || 0).toFixed(2);
    const cTitle = `${r.formatted}.${c.protein_atom} ↔ ${c.ligand_atom} · ${kindFullName(styleKey)} · ${dist2} Å`;

    let edgeMarkup = '';
    if (styleKey === 'hbond') {
      const donorLig = c.donor_is_ligand === true;
      const aFrom = donorLig ? pEnd : pStart;
      const aTo = donorLig ? pStart : pEnd;
      const ax = aTo.x - aFrom.x;
      const ay = aTo.y - aFrom.y;
      const aLen = Math.hypot(ax, ay) || 1;
      const aux = ax / aLen;
      const auy = ay / aLen;
      const anx = -auy;
      const any = aux;
      const base = { x: aTo.x - aux * 7.2, y: aTo.y - auy * 7.2 };
      const tip = { x: aTo.x + aux * 1.4, y: aTo.y + auy * 1.4 };
      const w1 = { x: base.x + anx * 4.0, y: base.y + any * 4.0 };
      const w2 = { x: base.x - anx * 4.0, y: base.y - any * 4.0 };
      const lineEnd = { x: base.x - aux * 1.5, y: base.y - auy * 1.5 };
      edgeMarkup =
        `<line x1="${fmtNum(aFrom.x)}" y1="${fmtNum(aFrom.y)}" x2="${fmtNum(lineEnd.x)}" y2="${fmtNum(lineEnd.y)}" stroke="${pal.stroke}" stroke-width="3.0" stroke-dasharray="1.6 6.0" stroke-linecap="round" />` +
        `<path d="M ${fmtNum(w1.x)} ${fmtNum(w1.y)} L ${fmtNum(tip.x)} ${fmtNum(tip.y)} L ${fmtNum(w2.x)} ${fmtNum(w2.y)} Z" fill="${pal.stroke}" />`;
    } else if (styleKey === 'salt') {
      edgeMarkup =
        `<line x1="${fmtNum(pStart.x + cnx * 2.1)}" y1="${fmtNum(pStart.y + cny * 2.1)}" x2="${fmtNum(pEnd.x + cnx * 2.1)}" y2="${fmtNum(pEnd.y + cny * 2.1)}" stroke="${pal.stroke}" stroke-width="1.8" />` +
        `<line x1="${fmtNum(pStart.x - cnx * 2.1)}" y1="${fmtNum(pStart.y - cny * 2.1)}" x2="${fmtNum(pEnd.x - cnx * 2.1)}" y2="${fmtNum(pEnd.y - cny * 2.1)}" stroke="${pal.stroke}" stroke-width="1.8" />`;
    } else if (styleKey === 'catpi' || styleKey === 'pipi') {
      const ctrl = {
        x: (pStart.x + tgt.x) * 0.5 + cnx * 14,
        y: (pStart.y + tgt.y) * 0.5 + cny * 14,
      };
      edgeMarkup =
        `<path d="M ${fmtNum(pStart.x)} ${fmtNum(pStart.y)} Q ${fmtNum(ctrl.x)} ${fmtNum(ctrl.y)} ${fmtNum(tgt.x)} ${fmtNum(tgt.y)}" fill="none" stroke="${pal.stroke}" stroke-width="2.2" stroke-dasharray="4.5 4" stroke-linecap="round" />` +
        `<circle cx="${fmtNum(tgt.x)}" cy="${fmtNum(tgt.y)}" r="5.5" fill="#ffffff" stroke="${pal.stroke}" stroke-width="1.4" />` +
        `<circle cx="${fmtNum(tgt.x)}" cy="${fmtNum(tgt.y)}" r="2.0" fill="${pal.stroke}" />`;
    } else if (styleKey === 'halogen') {
      edgeMarkup =
        `<line x1="${fmtNum(pStart.x)}" y1="${fmtNum(pStart.y)}" x2="${fmtNum(pEnd.x)}" y2="${fmtNum(pEnd.y)}" stroke="${pal.stroke}" stroke-width="2.1" stroke-dasharray="3.5 3.0" stroke-linecap="round" />` +
        `<circle cx="${fmtNum(pEnd.x)}" cy="${fmtNum(pEnd.y)}" r="2.8" fill="#ffffff" stroke="${pal.stroke}" stroke-width="1.35" />`;
    } else if (styleKey === 'metal') {
      edgeMarkup =
        `<line x1="${fmtNum(pStart.x)}" y1="${fmtNum(pStart.y)}" x2="${fmtNum(pEnd.x)}" y2="${fmtNum(pEnd.y)}" stroke="${pal.stroke}" stroke-width="2.4" stroke-dasharray="6 3" stroke-linecap="round" />` +
        `<circle cx="${fmtNum((pStart.x + pEnd.x) * 0.5)}" cy="${fmtNum((pStart.y + pEnd.y) * 0.5)}" r="3.0" fill="${pal.stroke}" stroke="#ffffff" stroke-width="1" />`;
    } else {
      const baseAng = Math.atan2(startPt.y - tgt.y, startPt.x - tgt.x);
      const rComb = 19;
      const a0 = baseAng - 0.55;
      const a1 = baseAng + 0.55;
      const cx0 = tgt.x + Math.cos(a0) * rComb;
      const cy0 = tgt.y + Math.sin(a0) * rComb;
      const cx1 = tgt.x + Math.cos(a1) * rComb;
      const cy1 = tgt.y + Math.sin(a1) * rComb;
      const teeth = [-0.42, -0.14, 0.14, 0.42]
        .map((dAng) => {
          const ta = baseAng + dAng;
          return `M ${fmtNum(tgt.x + Math.cos(ta) * rComb)} ${fmtNum(tgt.y + Math.sin(ta) * rComb)} L ${fmtNum(tgt.x + Math.cos(ta) * (rComb + 5.5))} ${fmtNum(tgt.y + Math.sin(ta) * (rComb + 5.5))}`;
        })
        .join(' ');
      edgeMarkup =
        `<path d="M ${fmtNum(cx0)} ${fmtNum(cy0)} A ${rComb} ${rComb} 0 0 1 ${fmtNum(cx1)} ${fmtNum(cy1)}" fill="none" stroke="${pal.stroke}" stroke-width="1.9" stroke-linecap="round" />` +
        `<path d="${teeth}" stroke="${pal.stroke}" stroke-width="1.35" stroke-linecap="round" />` +
        `<line x1="${fmtNum(startPt.x)}" y1="${fmtNum(startPt.y)}" x2="${fmtNum(tgt.x + Math.cos(baseAng) * (rComb + 5))}" y2="${fmtNum(tgt.y + Math.sin(baseAng) * (rComb + 5))}" stroke="${pal.stroke}" stroke-width="1.25" stroke-dasharray="2 3" opacity="0.68" />`;
    }

    const selGlow = isContactSelected
      ? `<line x1="${fmtNum(startPt.x)}" y1="${fmtNum(startPt.y)}" x2="${fmtNum(tgt.x)}" y2="${fmtNum(tgt.y)}" stroke="${pal.stroke}" stroke-width="6" opacity="0.28" stroke-linecap="round" />`
      : '';
    const hitLine = `<line x1="${fmtNum(startPt.x)}" y1="${fmtNum(startPt.y)}" x2="${fmtNum(tgt.x)}" y2="${fmtNum(tgt.y)}" stroke="transparent" stroke-width="12" />`;

    contactLayerEls.push(
      `<g class="kite-d2-contact kite-d2-itype" data-contact-id="${escapeXml(cid)}" data-itype="${styleKey}" data-res-key="${escapeXml(r.key)}" data-chain="${escapeXml(r.chain)}" data-res-seq="${r.res_seq}" data-res-name="${escapeXml(r.res_name)}" data-protein-atom="${escapeXml(c.protein_atom)}" data-ligand-atom="${escapeXml(c.ligand_atom)}" data-atom-idx="${c.ligand_atom_index ?? ''}" data-dist="${dist2}" data-p3d="${escapeXml(p3dStr)}" data-l3d="${escapeXml(l3dStr)}" style="cursor:pointer" opacity="${isDimmed ? '0.16' : '1'}">` +
      `<title>${escapeXml(cTitle)}</title>` +
      hitLine +
      selGlow +
      edgeMarkup +
      `</g>`
    );

    const showDist = isPinned || distanceMode === 'all' || (distanceMode === 'polar' && styleKey !== 'hydro');
    if (showDist) {
      const distStr = Number(c.distance_angstrom || 0).toFixed(1);
      const tw = Math.max(26, distStr.length * 7.2 + 8);
      const th = 16;
      const cands = [];
      for (const tFrac of [0.44, 0.32, 0.56, 0.22, 0.68]) {
        const bx = startPt.x + (tgt.x - startPt.x) * tFrac;
        const by = startPt.y + (tgt.y - startPt.y) * tFrac;
        const tPen = Math.abs(tFrac - 0.44) * 8;
        cands.push(
          { cx: bx + cnx * 10, cy: by + cny * 10, w: tw, h: th, penalty: tPen + 0 },
          { cx: bx - cnx * 10, cy: by - cny * 10, w: tw, h: th, penalty: tPen + 0.5 },
          { cx: bx, cy: by, w: tw, h: th, penalty: tPen + 2 },
          { cx: bx + cnx * 18, cy: by + cny * 18, w: tw, h: th, penalty: tPen + 3 },
          { cx: bx - cnx * 18, cy: by - cny * 18, w: tw, h: th, penalty: tPen + 3 }
        );
      }
      const bestDist = findBestBoxWithOverlap(cands, placedBoxes, 28, width - 28, 14, 304);
      if (bestDist.overlap === 0 || isPinned) {
        const dBox = bestDist.box;
        placedBoxes.push(dBox);
        pillOverlayEls.push(
          `<g class="kite-d2-dist-label kite-d2-itype" data-contact-id="${escapeXml(cid)}" data-itype="${styleKey}" opacity="${isDimmed ? '0.16' : '1'}" transform="translate(${fmtNum(dBox.cx)},${fmtNum(dBox.cy)})">` +
          `<text y="4" text-anchor="middle" font-size="12" font-weight="${isPinned ? '800' : '700'}" fill="${pal.txt}" paint-order="stroke" stroke="${theme.paper}" stroke-width="4.2" stroke-linejoin="round">${escapeXml(distStr)}</text>` +
          (isPinned
            ? `<line x1="${fmtNum(-tw * 0.34)}" y1="6.5" x2="${fmtNum(tw * 0.34)}" y2="6.5" stroke="${pal.stroke}" stroke-width="1.4" stroke-linecap="round" />`
            : '') +
          `</g>`
        );
      }
    }
  }

  let ligMinX = Infinity;
  let ligMaxX = -Infinity;
  let ligMinY = Infinity;
  let ligMaxY = -Infinity;
  for (const a of ligAtoms) {
    if (a.sx < ligMinX) ligMinX = a.sx;
    if (a.sx > ligMaxX) ligMaxX = a.sx;
    if (a.sy < ligMinY) ligMinY = a.sy;
    if (a.sy > ligMaxY) ligMaxY = a.sy;
  }
  ligMinX -= 12;
  ligMaxX += 12;
  ligMinY -= 12;
  ligMaxY += 12;

  // Pass 3c: Render structural water bridge nodes and their links
  const ligBondMids = (Array.isArray(report.ligand_bonds) ? report.ligand_bonds : [])
    .map((b) => {
      const a1 = ligAtoms[b.a];
      const a2 = ligAtoms[b.b];
      return a1 && a2 ? { x: (a1.sx + a2.sx) * 0.5, y: (a1.sy + a2.sy) * 0.5 } : null;
    })
    .filter(Boolean);
  for (const { wb, wPos, wPal, extBox, extText } of waterMetaList) {
    const wDimmed = activeFilter && activeFilter !== 'water';
    const parts = [];
    const waterDistLabels = [];
    for (const lc of wb.ligand_contacts || []) {
      const lAtom = ligAtoms[lc.ligand_atom_index];
      const tgt = lAtom ? { x: lAtom.sx, y: lAtom.sy } : toSvg(lc.target_x, lc.target_y);
      const dx = tgt.x - wPos.x;
      const dy = tgt.y - wPos.y;
      const dLen = Math.hypot(dx, dy) || 1;
      const ux = dx / dLen;
      const uy = dy / dLen;
      const nx = -uy;
      const ny = ux;
      const p1 = { x: wPos.x + ux * 11.5, y: wPos.y + uy * 11.5 };
      const p2 = { x: tgt.x - ux * 9.5, y: tgt.y - uy * 9.5 };
      parts.push(
        `<line x1="${fmtNum(p1.x)}" y1="${fmtNum(p1.y)}" x2="${fmtNum(p2.x)}" y2="${fmtNum(p2.y)}" stroke="${wPal.stroke}" stroke-width="1.8" stroke-dasharray="2.5 3.5" stroke-linecap="round" />`
      );
      if (distanceMode !== 'off') {
        const distStr = Number(lc.distance_angstrom || 0).toFixed(1);
        const tw = Math.max(26, distStr.length * 7.2 + 8);
        const mx = (p1.x + p2.x) * 0.5;
        const my = (p1.y + p2.y) * 0.5;
        const bestWd = findBestBoxWithOverlap(
          [
            { cx: mx + nx * 10, cy: my + ny * 10, w: tw, h: 16, penalty: 0 },
            { cx: mx - nx * 10, cy: my - ny * 10, w: tw, h: 16, penalty: 1 },
            { cx: mx, cy: my, w: tw, h: 16, penalty: 3 },
          ],
          placedBoxes,
          28,
          width - 28,
          14,
          304
        );
        if (bestWd.overlap === 0) {
          waterDistLabels.push({
            box: bestWd.box,
            svg:
              `<g class="kite-d2-dist-label kite-d2-itype" data-itype="water" opacity="${wDimmed ? '0.16' : '1'}" transform="translate(${fmtNum(bestWd.box.cx)},${fmtNum(bestWd.box.cy)})">` +
              `<text y="4" text-anchor="middle" font-size="12" font-weight="700" fill="${wPal.txt}" paint-order="stroke" stroke="${theme.paper}" stroke-width="4.0" stroke-linejoin="round">${escapeXml(distStr)}</text>` +
              `</g>`,
          });
        }
      }
    }
    let drawnProtLinks = 0;
    for (const pc of wb.protein_contacts || []) {
      const rNode = resMap.get(pc.residue_key);
      if (!rNode) continue;
      const targetNm = String(pc.protein_atom || '').trim().toUpperCase();
      const sa = rNode.scAtoms.find((s) => String(s.name || '').trim().toUpperCase() === targetNm);
      const pt = sa ? { x: sa.x, y: sa.y } : (['N', 'CA', 'C', 'O', 'OXT'].includes(targetNm) ? rNode.ca : rNode.tip);
      const dx = pt.x - wPos.x;
      const dy = pt.y - wPos.y;
      const dLen = Math.hypot(dx, dy) || 1;
      let crossesLigand = false;
      for (const t of [0.2, 0.35, 0.5, 0.65, 0.8]) {
        const qx = wPos.x + dx * t;
        const qy = wPos.y + dy * t;
        if (
          ligAtoms.some((a) => Math.hypot(qx - a.sx, qy - a.sy) < 14) ||
          ligBondMids.some((m) => Math.hypot(qx - m.x, qy - m.y) < 13)
        ) {
          crossesLigand = true;
          break;
        }
      }
      if (crossesLigand) continue;
      const p1 = { x: wPos.x + (dx / dLen) * 11, y: wPos.y + (dy / dLen) * 11 };
      parts.push(
        `<line x1="${fmtNum(p1.x)}" y1="${fmtNum(p1.y)}" x2="${fmtNum(pt.x)}" y2="${fmtNum(pt.y)}" stroke="${wPal.stroke}" stroke-width="1.5" stroke-dasharray="3 3" stroke-linecap="round" opacity="0.82" />`
      );
      drawnProtLinks++;
    }
    if (extBox && extText) {
      const dx = extBox.cx - wPos.x;
      const dy = extBox.cy - wPos.y;
      const dLen = Math.hypot(dx, dy) || 1;
      const p1 = { x: wPos.x + (dx / dLen) * 11, y: wPos.y + (dy / dLen) * 11 };
      parts.push(
        `<line x1="${fmtNum(p1.x)}" y1="${fmtNum(p1.y)}" x2="${fmtNum(extBox.cx)}" y2="${fmtNum(extBox.cy)}" stroke="${wPal.stroke}" stroke-width="1.5" stroke-dasharray="3 3" stroke-linecap="round" opacity="0.88" />`
      );
      pillOverlayEls.push(
        `<g class="kite-d2-water-bridge-res kite-d2-itype" data-itype="water" opacity="${wDimmed ? '0.16' : '1'}" transform="translate(${fmtNum(extBox.cx)},${fmtNum(extBox.cy)})">` +
        `<rect x="${fmtNum(-extBox.w * 0.5)}" y="-10" width="${fmtNum(extBox.w)}" height="20" rx="10" fill="${wPal.bg}" stroke="${wPal.stroke}" stroke-width="1.15" />` +
        `<text y="4" text-anchor="middle" font-size="12" font-weight="600" fill="${wPal.txt}">${escapeXml(extText)}</text>` +
        `</g>`
      );
      drawnProtLinks++;
    }

    if (Array.isArray(wb.protein_contacts) && wb.protein_contacts.length > 0 && drawnProtLinks === 0) {
      continue;
    }
    for (const wl of waterDistLabels) {
      placedBoxes.push(wl.box);
      pillOverlayEls.push(wl.svg);
    }

    const wCoords = Array.isArray(wb.coords_3d) && wb.coords_3d.length === 3
      ? wb.coords_3d.map((v) => Number(v).toFixed(3)).join(',')
      : '';
    const ligDesc = (wb.ligand_contacts || []).map((l) => `${l.ligand_atom} (${Number(l.distance_angstrom).toFixed(2)} Å)`).join(', ');
    const protDesc = (wb.protein_contacts || []).map((p) => `${p.chain}:${p.res_name}${p.res_seq}.${p.protein_atom} (${Number(p.distance_angstrom).toFixed(2)} Å)`).join(', ');
    const wTitle = `HOH ${wb.chain}:${wb.res_seq} · ${ligDesc} ↔ ${protDesc}`;

    waterLayerEls.push(
      `<g class="kite-d2-water-node kite-d2-itype" data-itype="water" data-water-key="${escapeXml(wb.key)}" data-chain="${escapeXml(wb.chain)}" data-res-seq="${wb.res_seq}" data-water-label="${escapeXml(wTitle)}" data-coords="${escapeXml(wCoords)}" style="cursor:pointer" opacity="${wDimmed ? '0.16' : '1'}">` +
      `<title>${escapeXml(wTitle)}</title>` +
      parts.join('') +
      `<circle cx="${fmtNum(wPos.x)}" cy="${fmtNum(wPos.y)}" r="10.5" fill="${wPal.bg}" stroke="${wPal.stroke}" stroke-width="1.4" />` +
      `<text x="${fmtNum(wPos.x)}" y="${fmtNum(wPos.y + 4)}" text-anchor="middle" font-size="12" font-weight="700" fill="${wPal.txt}">W</text>` +
      `</g>`
    );
  }

  // 3b. Real 3D Non-Local Pocket Residue-Residue Links (only when Pocket links layer is active, frameless/subtle)
  const residueLinksEls = [];
  const rawLinks = showPocketLinks && Array.isArray(report.residue_links) ? report.residue_links : [];
  if (rawLinks.length > 0) {
    const ligXs = ligAtoms.map((a) => a.sx);
    const ligYs = ligAtoms.map((a) => a.sy);
    const ligMinX = Math.min(...ligXs) - 18;
    const ligMaxX = Math.max(...ligXs) + 18;
    const ligMinY = Math.min(...ligYs) - 16;
    const ligMaxY = Math.max(...ligYs) + 16;
    const inLigBox = (px, py) => px >= ligMinX && px <= ligMaxX && py >= ligMinY && py <= ligMaxY;
    const clampStage = (px, py) => ({
      x: Math.max(24, Math.min(width - 24, px)),
      y: Math.max(18, Math.min(298, py)),
    });
    const clampOuter = (px, py) => ({
      x: Math.max(18, Math.min(width - 18, px)),
      y: Math.max(14, Math.min(304, py)),
    });
    const resolveAnchor = (resNode, atomName, isBb) => {
      if (!resNode) return null;
      if (isBb) return resNode.ca;
      const target = String(atomName || '').trim().toUpperCase();
      if (target) {
        const hit = resNode.scAtoms.find((sa) => String(sa.name || '').trim().toUpperCase() === target);
        if (hit) return { x: hit.x, y: hit.y };
        if (['N', 'CA', 'C', 'O', 'OXT'].includes(target)) return resNode.ca;
      }
      return resNode.tip || resNode.ca;
    };

    for (const lk of rawLinks) {
      const ra = resMap.get(lk.from_residue_key);
      const rb = resMap.get(lk.to_residue_key);
      if (!ra || !rb) continue;
      const p1 = resolveAnchor(ra, lk.from_atom, lk.is_backbone);
      const p2 = resolveAnchor(rb, lk.to_atom, lk.is_backbone);
      if (!p1 || !p2) continue;
      const chordLen = Math.hypot(p2.x - p1.x, p2.y - p1.y);
      if (chordLen < 4) continue;

      const styleKey = kindToStyleKey(lk.kind);
      presentTypes.add(styleKey);
      const lPal = kindPalette(theme, styleKey);
      const dimmed = activeFilter && activeFilter !== styleKey;

      const a1 = Math.atan2(p1.y - ligCenter.y, p1.x - ligCenter.x);
      const a2 = Math.atan2(p2.y - ligCenter.y, p2.x - ligCenter.x);
      let dAng = a2 - a1;
      while (dAng > Math.PI) dAng -= 2 * Math.PI;
      while (dAng < -Math.PI) dAng += 2 * Math.PI;

      const midX = (p1.x + p2.x) * 0.5;
      const midY = (p1.y + p2.y) * 0.5;
      let outX = midX - ligCenter.x;
      let outY = midY - ligCenter.y;
      const outLen = Math.hypot(outX, outY);
      if (outLen > 1) {
        outX /= outLen;
        outY /= outLen;
      } else {
        outX = -(p2.y - p1.y) / chordLen;
        outY = (p2.x - p1.x) / chordLen;
      }

      const qCtrl = clampStage(midX + outX * Math.max(16, Math.min(36, chordLen * 0.24)), midY + outY * Math.max(16, Math.min(36, chordLen * 0.24)));
      let hitsLig = false;
      for (const t of [0.15, 0.3, 0.5, 0.7, 0.85]) {
        const omt = 1 - t;
        const qx = omt * omt * p1.x + 2 * omt * t * qCtrl.x + t * t * p2.x;
        const qy = omt * omt * p1.y + 2 * omt * t * qCtrl.y + t * t * p2.y;
        if (inLigBox(qx, qy)) {
          hitsLig = true;
          break;
        }
      }

      let pathD = '';
      let twinA = '';
      let twinB = '';
      let evalLinkPt = null;
      let evalLinkNorm = null;

      if (Math.abs(dAng) <= 1.15 && !hitsLig) {
        const tLen = chordLen || 1;
        const midNx = -(p2.y - p1.y) / tLen;
        const midNy = (p2.x - p1.x) / tLen;
        evalLinkPt = (t) => {
          const omt = 1 - t;
          return {
            x: omt * omt * p1.x + 2 * omt * t * qCtrl.x + t * t * p2.x,
            y: omt * omt * p1.y + 2 * omt * t * qCtrl.y + t * t * p2.y,
          };
        };
        evalLinkNorm = (t) => {
          const omt = 1 - t;
          const dx = 2 * omt * (qCtrl.x - p1.x) + 2 * t * (p2.x - qCtrl.x);
          const dy = 2 * omt * (qCtrl.y - p1.y) + 2 * t * (p2.y - qCtrl.y);
          const dl = Math.hypot(dx, dy) || 1;
          return { x: -dy / dl, y: dx / dl };
        };
        pathD = `M ${fmtNum(p1.x)} ${fmtNum(p1.y)} Q ${fmtNum(qCtrl.x)} ${fmtNum(qCtrl.y)} ${fmtNum(p2.x)} ${fmtNum(p2.y)}`;
        if (styleKey === 'salt') {
          twinA = `M ${fmtNum(p1.x + midNx * 1.65)} ${fmtNum(p1.y + midNy * 1.65)} Q ${fmtNum(qCtrl.x + midNx * 1.65)} ${fmtNum(qCtrl.y + midNy * 1.65)} ${fmtNum(p2.x + midNx * 1.65)} ${fmtNum(p2.y + midNy * 1.65)}`;
          twinB = `M ${fmtNum(p1.x - midNx * 1.65)} ${fmtNum(p1.y - midNy * 1.65)} Q ${fmtNum(qCtrl.x - midNx * 1.65)} ${fmtNum(qCtrl.y - midNy * 1.65)} ${fmtNum(p2.x - midNx * 1.65)} ${fmtNum(p2.y - midNy * 1.65)}`;
        }
      } else {
        const rx0 = Math.max((ligMaxX - ligMinX) * 0.5 + 34, 150);
        const ry0 = Math.max((ligMaxY - ligMinY) * 0.5 + 30, 88);
        const e1 = Math.hypot((p1.x - ligCenter.x) / rx0, (p1.y - ligCenter.y) / ry0);
        const e2 = Math.hypot((p2.x - ligCenter.x) / rx0, (p2.y - ligCenter.y) / ry0);
        const sectorMid = a1 + dAng * 0.5;
        let maxSectorE = 0;
        for (const rNode of residues) {
          const ar = Math.atan2(rNode.ca.y - ligCenter.y, rNode.ca.x - ligCenter.x);
          let rel = ar - sectorMid;
          while (rel > Math.PI) rel -= 2 * Math.PI;
          while (rel < -Math.PI) rel += 2 * Math.PI;
          if (Math.abs(rel) <= Math.abs(dAng) * 0.5 + 0.35) {
            const eCa = Math.hypot((rNode.ca.x - ligCenter.x) / rx0, (rNode.ca.y - ligCenter.y) / ry0);
            if (eCa > maxSectorE) maxSectorE = eCa;
          }
        }
        const eRad = Math.max(1.22, Math.max(e1, e2, maxSectorE) + 0.22);
        const c1 = clampOuter(
          ligCenter.x + Math.cos(a1 + dAng * 0.33) * rx0 * eRad,
          ligCenter.y + Math.sin(a1 + dAng * 0.33) * ry0 * eRad
        );
        const c2 = clampOuter(
          ligCenter.x + Math.cos(a1 + dAng * 0.67) * rx0 * eRad,
          ligCenter.y + Math.sin(a1 + dAng * 0.67) * ry0 * eRad
        );
        const tanX = c2.x + p2.x - p1.x - c1.x;
        const tanY = c2.y + p2.y - p1.y - c1.y;
        const tanLen = Math.hypot(tanX, tanY) || 1;
        const midNx = -tanY / tanLen;
        const midNy = tanX / tanLen;
        evalLinkPt = (t) => {
          const omt = 1 - t;
          const omt2 = omt * omt;
          const t2 = t * t;
          return {
            x: omt2 * omt * p1.x + 3 * omt2 * t * c1.x + 3 * omt * t2 * c2.x + t2 * t * p2.x,
            y: omt2 * omt * p1.y + 3 * omt2 * t * c1.y + 3 * omt * t2 * c2.y + t2 * t * p2.y,
          };
        };
        evalLinkNorm = (t) => {
          const omt = 1 - t;
          const dx = 3 * omt * omt * (c1.x - p1.x) + 6 * omt * t * (c2.x - c1.x) + 3 * t * t * (p2.x - c2.x);
          const dy = 3 * omt * omt * (c1.y - p1.y) + 6 * omt * t * (c2.y - c1.y) + 3 * t * t * (p2.y - c2.y);
          const dl = Math.hypot(dx, dy) || 1;
          return { x: -dy / dl, y: dx / dl };
        };
        pathD = `M ${fmtNum(p1.x)} ${fmtNum(p1.y)} C ${fmtNum(c1.x)} ${fmtNum(c1.y)}, ${fmtNum(c2.x)} ${fmtNum(c2.y)}, ${fmtNum(p2.x)} ${fmtNum(p2.y)}`;
        if (styleKey === 'salt') {
          twinA = `M ${fmtNum(p1.x + midNx * 1.65)} ${fmtNum(p1.y + midNy * 1.65)} C ${fmtNum(c1.x + midNx * 1.65)} ${fmtNum(c1.y + midNy * 1.65)}, ${fmtNum(c2.x + midNx * 1.65)} ${fmtNum(c2.y + midNy * 1.65)}, ${fmtNum(p2.x + midNx * 1.65)} ${fmtNum(p2.y + midNy * 1.65)}`;
          twinB = `M ${fmtNum(p1.x - midNx * 1.65)} ${fmtNum(p1.y - midNy * 1.65)} C ${fmtNum(c1.x - midNx * 1.65)} ${fmtNum(c1.y - midNy * 1.65)}, ${fmtNum(c2.x - midNx * 1.65)} ${fmtNum(c2.y - midNy * 1.65)}, ${fmtNum(p2.x - midNx * 1.65)} ${fmtNum(p2.y - midNy * 1.65)}`;
        }
      }

      let linkMarkup = '';
      if (styleKey === 'salt') {
        linkMarkup =
          `<path d="${twinA}" fill="none" stroke="${lPal.stroke}" stroke-width="1.3" stroke-linecap="round" opacity="0.72" />` +
          `<path d="${twinB}" fill="none" stroke="${lPal.stroke}" stroke-width="1.3" stroke-linecap="round" opacity="0.72" />`;
      } else if (styleKey === 'disulfide') {
        linkMarkup =
          `<path d="${pathD}" fill="none" stroke="${lPal.stroke}" stroke-width="1.9" stroke-linecap="round" opacity="0.78" />` +
          `<circle cx="${fmtNum(p1.x)}" cy="${fmtNum(p1.y)}" r="2.0" fill="${lPal.stroke}" />` +
          `<circle cx="${fmtNum(p2.x)}" cy="${fmtNum(p2.y)}" r="2.0" fill="${lPal.stroke}" />`;
      } else {
        const dash = styleKey === 'hbond' ? '3.5 3.5' : '4.5 3.5';
        linkMarkup =
          `<path d="${pathD}" fill="none" stroke="${lPal.stroke}" stroke-width="1.45" stroke-dasharray="${dash}" stroke-linecap="round" opacity="0.72" />` +
          `<circle cx="${fmtNum(p1.x)}" cy="${fmtNum(p1.y)}" r="1.9" fill="#ffffff" stroke="${lPal.stroke}" stroke-width="1.05" />` +
          `<circle cx="${fmtNum(p2.x)}" cy="${fmtNum(p2.y)}" r="1.9" fill="#ffffff" stroke="${lPal.stroke}" stroke-width="1.05" />`;
      }

      const distStr = Number(lk.distance_angstrom || 0).toFixed(2);
      const linkTitle = `${ra.formatted}.${lk.from_atom || '?'} ↔ ${rb.formatted}.${lk.to_atom || '?'} · ${kindFullName(styleKey)} · ${distStr} Å`;
      residueLinksEls.push(
        `<g class="kite-d2-itype kite-d2-reslink" data-itype="${styleKey}" data-res-a="${escapeXml(lk.from_residue_key)}" data-res-b="${escapeXml(lk.to_residue_key)}" opacity="${dimmed ? '0.16' : '1'}">` +
        `<title>${escapeXml(linkTitle)}</title>` +
        `${linkMarkup}</g>`
      );
    }
  }

  // 4. Central Ligand Rendering (Satin 2.5D Ball-and-Stick OR Editorial Ink+Halo)
  const lb = theme.ligBond;
  const ringFills = [];
  const aromaticLoops = [];
  for (const ring of Array.isArray(report.ligand_rings) ? report.ligand_rings : []) {
    const pts = (ring.atom_indices || []).map((i) => ligAtoms[i]).filter(Boolean);
    if (pts.length >= 3) {
      ringFills.push(
        `<polygon points="${pts.map((p) => `${fmtNum(p.sx)},${fmtNum(p.sy)}`).join(' ')}" fill="${lb.fill}" fill-opacity="0.92" stroke="none" />`
      );
      if (ring.is_aromatic && pts.length >= 5) {
        const rc = toSvg(ring.cx, ring.cy);
        const radPx = Math.max(5.5, Math.min(18, (ring.radius || 1.32) * scale * 0.56));
        aromaticLoops.push(
          `<circle cx="${fmtNum(rc.x)}" cy="${fmtNum(rc.y)}" r="${fmtNum(radPx)}" fill="none" stroke="${lb.kekule}" stroke-width="1.35" stroke-dasharray="3.5 2.5" opacity="0.72" />`
        );
      }
    }
  }

  const bondOuter = [];
  const bondCore = [];
  const bondSheen = [];
  const doubleStrokes = [];
  for (const b of Array.isArray(report.ligand_bonds) ? report.ligand_bonds : []) {
    const a1 = ligAtoms[b.a];
    const a2 = ligAtoms[b.b];
    if (!a1 || !a2) continue;
    const dx = a2.sx - a1.sx;
    const dy = a2.sy - a1.sy;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    bondOuter.push(`<line x1="${fmtNum(a1.sx)}" y1="${fmtNum(a1.sy)}" x2="${fmtNum(a2.sx)}" y2="${fmtNum(a2.sy)}" />`);
    if (b.order === 'triple') {
      doubleStrokes.push(
        `<line x1="${fmtNum(a1.sx + nx * 2.6)}" y1="${fmtNum(a1.sy + ny * 2.6)}" x2="${fmtNum(a2.sx + nx * 2.6)}" y2="${fmtNum(a2.sy + ny * 2.6)}" stroke="${lb.core}" stroke-width="1.55" stroke-linecap="round" />` +
        `<line x1="${fmtNum(a1.sx)}" y1="${fmtNum(a1.sy)}" x2="${fmtNum(a2.sx)}" y2="${fmtNum(a2.sy)}" stroke="${lb.core}" stroke-width="1.55" stroke-linecap="round" />` +
        `<line x1="${fmtNum(a1.sx - nx * 2.6)}" y1="${fmtNum(a1.sy - ny * 2.6)}" x2="${fmtNum(a2.sx - nx * 2.6)}" y2="${fmtNum(a2.sy - ny * 2.6)}" stroke="${lb.core}" stroke-width="1.55" stroke-linecap="round" />`
      );
    } else if (b.order === 'double') {
      doubleStrokes.push(
        `<line x1="${fmtNum(a1.sx + nx * 2.2)}" y1="${fmtNum(a1.sy + ny * 2.2)}" x2="${fmtNum(a2.sx + nx * 2.2)}" y2="${fmtNum(a2.sy + ny * 2.2)}" stroke="${lb.core}" stroke-width="2.1" stroke-linecap="round" />` +
        `<line x1="${fmtNum(a1.sx - nx * 2.2)}" y1="${fmtNum(a1.sy - ny * 2.2)}" x2="${fmtNum(a2.sx - nx * 2.2)}" y2="${fmtNum(a2.sy - ny * 2.2)}" stroke="${lb.core}" stroke-width="2.1" stroke-linecap="round" />`
      );
    } else {
      bondCore.push(`<line x1="${fmtNum(a1.sx)}" y1="${fmtNum(a1.sy)}" x2="${fmtNum(a2.sx)}" y2="${fmtNum(a2.sy)}" />`);
      if (lb.sheenShow) {
        bondSheen.push(
          `<line x1="${fmtNum(a1.sx + nx * 0.9)}" y1="${fmtNum(a1.sy + ny * 0.9 - 0.6)}" x2="${fmtNum(a2.sx + nx * 0.9)}" y2="${fmtNum(a2.sy + ny * 0.9 - 0.6)}" />`
        );
      }
    }
  }

  const carbonSpheres = [];
  const heteroNodes = [];
  const ligHalos = [];
  for (const a of ligAtoms) {
    const elem = String(a.elem || 'C').toUpperCase();
    ligHalos.push(
      `<circle class="kite-d2-atom-hl" data-atom-idx="${a.index}" cx="${fmtNum(a.sx)}" cy="${fmtNum(a.sy)}" r="15" fill="none" stroke="${theme.hb.stroke}" stroke-width="2.6" opacity="0" />`
    );
    if (elem === 'C') {
      if (lb.cSpheres) {
        carbonSpheres.push(
          `<circle cx="${fmtNum(a.sx)}" cy="${fmtNum(a.sy)}" r="4.1" fill="url(#${idPrefix}-lc)" stroke="#263238" stroke-width="${theme.outlineW > 0 ? 1.1 : 0}" />`
        );
      }
    } else {
      const txt = a.label || elem;
      if (theme.ligMode === 'ink') {
        heteroNodes.push(
          `<text x="${fmtNum(a.sx)}" y="${fmtNum(a.sy + 4)}" text-anchor="middle" font-size="12" font-weight="700" fill="${cpkFlatColor(theme, elem)}" paint-order="stroke" stroke="${theme.paper}" stroke-width="4.4" stroke-linejoin="round">${escapeXml(txt)}</text>`
        );
      } else {
        const gId = cpkGradientId(idPrefix, elem);
        const wide = txt.length > 1;
        heteroNodes.push(
          (wide
            ? `<rect x="${fmtNum(a.sx - 13)}" y="${fmtNum(a.sy - 9.5)}" width="26" height="19" rx="9.5" fill="url(#${gId})" stroke="#263238" stroke-width="${theme.outlineW}" />`
            : `<circle cx="${fmtNum(a.sx)}" cy="${fmtNum(a.sy)}" r="9.2" fill="url(#${gId})" stroke="#263238" stroke-width="${theme.outlineW}" />`) +
          `<text x="${fmtNum(a.sx)}" y="${fmtNum(a.sy + 4)}" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">${escapeXml(txt)}</text>`
        );
      }
    }
  }

  // 5. Auto-Pruned 1-Row Editorial Legend Strip (strictly present interaction kinds, >=12px font)
  const hiddenCount = Number(report.hidden_partner_count || 0);
  const hbGlyph =
    `<line x1="0" y1="0" x2="17" y2="0" stroke="${theme.hb.stroke}" stroke-width="3.0" stroke-dasharray="1.6 5.5" stroke-linecap="round" />` +
    `<path d="M 15 -3.5 L 22 0 L 15 3.5 Z" fill="${theme.hb.stroke}" />`;
  const xbGlyph =
    `<line x1="0" y1="0" x2="15" y2="0" stroke="#0d9488" stroke-width="2.1" stroke-dasharray="3.5 2.5" stroke-linecap="round" />` +
    `<circle cx="18" cy="0" r="2.8" fill="#ffffff" stroke="#0d9488" stroke-width="1.35" />`;
  const sbGlyph =
    `<line x1="0" y1="-2" x2="18" y2="-2" stroke="${theme.sb.stroke}" stroke-width="1.8" />` +
    `<line x1="0" y1="2" x2="18" y2="2" stroke="${theme.sb.stroke}" stroke-width="1.8" />`;
  const mtGlyph =
    `<line x1="0" y1="0" x2="18" y2="0" stroke="${theme.mt.stroke}" stroke-width="2.2" stroke-dasharray="5 2.5" stroke-linecap="round" />` +
    `<circle cx="9" cy="0" r="2.8" fill="${theme.mt.stroke}" stroke="#ffffff" stroke-width="1" />`;
  const cpGlyph =
    `<line x1="0" y1="0" x2="14" y2="0" stroke="${theme.cp.stroke}" stroke-width="2.2" stroke-dasharray="4 3.5" stroke-linecap="round" />` +
    `<circle cx="18" cy="0" r="3.6" fill="#ffffff" stroke="${theme.cp.stroke}" stroke-width="1.3" />` +
    `<circle cx="18" cy="0" r="1.5" fill="${theme.cp.stroke}" />`;
  const ppGlyph =
    `<line x1="0" y1="0" x2="14" y2="0" stroke="${theme.pp.stroke}" stroke-width="2.2" stroke-dasharray="4 3.5" stroke-linecap="round" />` +
    `<circle cx="18" cy="0" r="3.6" fill="#ffffff" stroke="${theme.pp.stroke}" stroke-width="1.3" />`;
  const hyGlyph =
    `<path d="M 0 3 Q 9 -5 18 3" fill="none" stroke="${theme.hy.stroke}" stroke-width="2.0" stroke-linecap="round" />`;
  const waGlyph =
    `<circle cx="9" cy="0" r="7.5" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.2" />` +
    `<text x="9" y="4" text-anchor="middle" font-size="12" font-weight="700" fill="#0369a1">W</text>`;
  const solGlyph =
    `<line x1="2" y1="0" x2="16" y2="0" stroke="${theme.sol.band}" stroke-width="6.5" stroke-linecap="round" />` +
    `<line x1="2" y1="0" x2="16" y2="0" stroke="${theme.sol.dash}" stroke-width="1.2" stroke-dasharray="2.5 2.5" stroke-linecap="round" />`;

  const legendSpec = [
    { key: 'hbond', label: 'H-Bond', glyph: hbGlyph, textX: 26 },
    { key: 'halogen', label: 'Halogen', glyph: xbGlyph, textX: 25 },
    { key: 'salt', label: 'Salt (±)', glyph: sbGlyph, textX: 23 },
    { key: 'metal', label: 'Metal', glyph: mtGlyph, textX: 23 },
    { key: 'catpi', label: 'Cat–π', glyph: cpGlyph, textX: 26 },
    { key: 'pipi', label: 'π–π', glyph: ppGlyph, textX: 26 },
    { key: 'hydro', label: 'vdW', glyph: hyGlyph, textX: 23 },
    { key: 'water', label: 'Water', glyph: waGlyph, textX: 21 },
    { key: 'solvent', label: 'Solvent', glyph: solGlyph, textX: 22 },
  ].filter((item) => presentTypes.has(item.key));

  const legendItemsMarkup = [];
  let lx = 16;
  for (const item of legendSpec) {
    legendItemsMarkup.push(
      renderLegendItemFilter(336, lx, theme.text, item.key, item.glyph, item.label, !isExport, item.textX)
    );
    lx += item.textX + item.label.length * 7.1 + 14;
  }

  const chainEntries = [];
  for (const [ch, pal] of chainColorMap.entries()) {
    chainEntries.push({ ch, pal });
  }
  const chainLegendParts = [];
  let metaRightText = 'Dist: Å';
  if (hiddenCount > 0) {
    metaRightText += ` · +${hiddenCount} ${hiddenCount === 1 ? 'contact' : 'contacts'}`;
  }
  if (showBackboneRibbon && isMultiChain && chainEntries.length > 0) {
    let cx = 804 - metaRightText.length * 6.8 - chainEntries.slice(0, 2).length * 42 - 8;
    if (cx > lx + 8) {
      for (const ce of chainEntries.slice(0, 2)) {
        chainLegendParts.push(
          `<g transform="translate(${fmtNum(cx)},336)">` +
          `<rect x="0" y="-2.2" width="14" height="4.4" rx="2.2" fill="${ce.pal.front}" stroke="${ce.pal.stroke}" stroke-width="0.9" />` +
          `<text x="19" y="4" font-size="12" font-weight="600" fill="${theme.text}">${escapeXml(ce.ch)}</text>` +
          `</g>`
        );
        cx += 42;
      }
    }
  }

  const legendLayer =
    `<g id="${idPrefix}-legend">` +
    `<rect x="1" y="314" width="818" height="41" fill="${theme.legBg}" />` +
    `<line x1="0" y1="314" x2="820" y2="314" stroke="${theme.border}" stroke-width="1.2" />` +
    legendItemsMarkup.join('') +
    chainLegendParts.join('') +
    `<text x="804" y="340" text-anchor="end" font-size="12" font-weight="600" fill="${theme.muted}">${escapeXml(metaRightText)}</text>` +
    `</g>`;

  return (
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" font-family="Inter, 'Segoe UI', system-ui, -apple-system, sans-serif" ${rootDims} role="img" aria-label="${escapeXml(`${report.complex_id || ''} ${report.ligand_res || ''} 2D Pocket Interaction Diagram`)}">` +
    defs +
    `<rect x="0" y="0" width="${width}" height="${height}" fill="${theme.paper}" />` +
    `<ellipse cx="410" cy="158" rx="305" ry="126" fill="url(#${idPrefix}-pw)" />` +
    `<g class="kite-d2-solvent-layer">${solventEls.join('')}</g>` +
    `<g class="kite-d2-ribbons-layer">${ribbonEls.join('')}</g>` +
    `<g class="kite-d2-reslinks-layer">${residueLinksEls.join('')}</g>` +
    `<g class="kite-d2-contacts-layer">${contactLayerEls.join('')}</g>` +
    `<g class="kite-d2-waters-layer">${waterLayerEls.join('')}</g>` +
    `<g class="kite-d2-ligand-layer">` +
    ligHalos.join('') +
    ringFills.join('') +
    aromaticLoops.join('') +
    `<g fill="none" stroke="${lb.outer}" stroke-width="${lb.outerW}" stroke-linecap="round" stroke-linejoin="round">${bondOuter.join('')}</g>` +
    `<g fill="none" stroke="${lb.core}" stroke-width="${lb.coreW}" stroke-linecap="round" stroke-linejoin="round">${bondCore.join('')}</g>` +
    doubleStrokes.join('') +
    (bondSheen.length > 0
      ? `<g fill="none" stroke="${lb.sheen}" stroke-width="1.3" stroke-linecap="round" opacity="0.68">${bondSheen.join('')}</g>`
      : '') +
    carbonSpheres.join('') +
    heteroNodes.join('') +
    `</g>` +
    `<g class="kite-d2-residues-layer">${residueEls.join('')}</g>` +
    `<g class="kite-d2-pills-layer">${pillOverlayEls.join('')}</g>` +
    legendLayer +
    `</svg>`
  );
}

/**
 * Attaches click & hover bindings directly to rendered residue nodes and legend filter buttons
 * (no reliance on event bubbling so both real browsers and MockElement test DOMs work cleanly).
 */
export function bindInteractionDiagram2dEvents(container, callbacks = {}) {
  if (!container || typeof container.querySelectorAll !== 'function') return;
  const {
    onResidueClick,
    onResidueHover,
    onContactClick,
    onContactHover,
    onWaterClick,
    onFilterChange,
    getActiveFilter,
  } = callbacks;

  const parseCoords3d = (raw) => {
    if (!raw) return null;
    const parts = String(raw).split(',').map((s) => Number(s.trim()));
    return parts.length === 3 && parts.every(Number.isFinite) ? parts : null;
  };

  const setAtomHighlight = (atomIdx, active) => {
    const halos = container.querySelectorAll('.kite-d2-atom-hl');
    for (const h of halos) {
      const match = String(h.getAttribute('data-atom-idx') ?? '') === String(atomIdx ?? '');
      h.setAttribute('opacity', active && match ? '0.95' : '0');
    }
  };

  const applyTypeFilter = (filterKey) => {
    const itypes = container.querySelectorAll('.kite-d2-itype');
    for (const el of itypes) {
      const k = el.getAttribute('data-itype');
      el.setAttribute('opacity', !filterKey || k === filterKey ? '1' : '0.16');
    }
  };

  const resNodes = container.querySelectorAll('.kite-d2-res-node');
  for (const node of resNodes) {
    const payload = {
      key: node.getAttribute('data-res-key') || '',
      chain: node.getAttribute('data-chain') || '',
      resSeq: Number.parseInt(node.getAttribute('data-res-seq') || '0', 10),
      resName: node.getAttribute('data-res-name') || '',
      label: node.getAttribute('data-res-label') || '',
      atomIdx: node.getAttribute('data-atom-idx') || '',
    };
    node.addEventListener('click', () => {
      onResidueClick?.(payload);
    });
    node.addEventListener('mouseenter', () => {
      if (payload.atomIdx !== '') setAtomHighlight(payload.atomIdx, true);
      onResidueHover?.(payload);
    });
    node.addEventListener('mouseleave', () => {
      setAtomHighlight('', false);
      onResidueHover?.(null);
    });
  }

  const contactNodes = container.querySelectorAll('.kite-d2-contact');
  for (const cNode of contactNodes) {
    const cPayload = {
      id: cNode.getAttribute('data-contact-id') || '',
      styleKey: cNode.getAttribute('data-itype') || '',
      residueKey: cNode.getAttribute('data-res-key') || '',
      chain: cNode.getAttribute('data-chain') || '',
      resSeq: Number.parseInt(cNode.getAttribute('data-res-seq') || '0', 10),
      resName: cNode.getAttribute('data-res-name') || '',
      proteinAtom: cNode.getAttribute('data-protein-atom') || '',
      ligandAtom: cNode.getAttribute('data-ligand-atom') || '',
      atomIdx: cNode.getAttribute('data-atom-idx') || '',
      dist: cNode.getAttribute('data-dist') || '',
      proteinCoords3d: parseCoords3d(cNode.getAttribute('data-p3d')),
      ligandCoords3d: parseCoords3d(cNode.getAttribute('data-l3d')),
    };
    cNode.addEventListener('click', () => {
      onContactClick?.(cPayload);
    });
    cNode.addEventListener('mouseenter', () => {
      if (cPayload.atomIdx !== '') setAtomHighlight(cPayload.atomIdx, true);
      onContactHover?.(cPayload);
    });
    cNode.addEventListener('mouseleave', () => {
      setAtomHighlight('', false);
      onContactHover?.(null);
    });
  }

  const waterNodes = container.querySelectorAll('.kite-d2-water-node');
  for (const wNode of waterNodes) {
    const wPayload = {
      key: wNode.getAttribute('data-water-key') || '',
      chain: wNode.getAttribute('data-chain') || '',
      resSeq: Number.parseInt(wNode.getAttribute('data-res-seq') || '0', 10),
      label: wNode.getAttribute('data-water-label') || '',
      coords3d: parseCoords3d(wNode.getAttribute('data-coords')),
    };
    wNode.addEventListener('click', () => {
      onWaterClick?.(wPayload);
    });
  }

  const legFilters = container.querySelectorAll('.kite-d2-leg-filter');
  for (const lf of legFilters) {
    const fKey = lf.getAttribute('data-filter') || '';
    lf.addEventListener('click', () => {
      const current = typeof getActiveFilter === 'function' ? getActiveFilter() : null;
      const next = current === fKey ? null : fKey;
      applyTypeFilter(next);
      onFilterChange?.(next);
    });
    lf.addEventListener('mouseenter', () => {
      const current = typeof getActiveFilter === 'function' ? getActiveFilter() : null;
      if (!current) applyTypeFilter(fKey);
    });
    lf.addEventListener('mouseleave', () => {
      const current = typeof getActiveFilter === 'function' ? getActiveFilter() : null;
      applyTypeFilter(current);
    });
  }
}

export function normalizeSvgMarkupForRaster(svgMarkup) {
  let svg = String(svgMarkup || '').trim();
  const vbMatch = svg.match(/viewBox=["']0\s+0\s+([0-9.]+)\s+([0-9.]+)["']/i);
  const width = Math.max(1, Math.round(vbMatch ? Number(vbMatch[1]) : 820) || 820);
  const height = Math.max(1, Math.round(vbMatch ? Number(vbMatch[2]) : 356) || 356);
  svg = svg.replace(/^<svg\b([^>]*)>/i, (_, attrs) => {
    let nextAttrs = attrs
      .replace(/\swidth=(?:"[^"]*"|'[^']*')/gi, '')
      .replace(/\sheight=(?:"[^"]*"|'[^']*')/gi, '')
      .replace(/height\s*:\s*auto\s*;?/gi, '');
    if (!/\bxmlns\s*=/.test(nextAttrs)) {
      nextAttrs = ` xmlns="http://www.w3.org/2000/svg"${nextAttrs}`;
    }
    return `<svg${nextAttrs} width="${width}" height="${height}">`;
  });
  return { svg, width, height };
}

export function diagramSvgToBytes(svgMarkup) {
  return new TextEncoder().encode(String(svgMarkup || ''));
}

export async function svgMarkupToPngBytes(svgMarkup, scale = 3) {
  if (typeof Image === 'undefined' || typeof document === 'undefined') {
    throw new Error('Canvas/Image rasterizer is unavailable in this environment.');
  }
  const { svg, width: vbW, height: vbH } = normalizeSvgMarkupForRaster(svgMarkup);
  const numericScale = Math.max(1, Math.min(6, Number(scale) || 3));
  const w = Math.max(1, Math.round(vbW * numericScale));
  const h = Math.max(1, Math.round(vbH * numericScale));

  const loadImg = (src) =>
    new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error('Failed to decode SVG markup into image for PNG rasterization.'));
      im.src = src;
    });

  let img;
  try {
    const dataUrl = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
    img = await loadImg(dataUrl);
  } catch (dataErr) {
    if (typeof Blob === 'undefined' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
      throw dataErr;
    }
    const blobUrl = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml;charset=utf-8' }));
    try {
      img = await loadImg(blobUrl);
    } finally {
      URL.revokeObjectURL(blobUrl);
    }
  }

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Failed to obtain 2D canvas context for PNG rasterization.');
  }
  ctx.imageSmoothingEnabled = true;
  if ('imageSmoothingQuality' in ctx) ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, w, h);

  if (typeof canvas.toBlob === 'function') {
    const pngBlob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (pngBlob && typeof pngBlob.arrayBuffer === 'function') {
      return new Uint8Array(await pngBlob.arrayBuffer());
    }
  }
  if (typeof canvas.toDataURL === 'function') {
    const dataUrl = canvas.toDataURL('image/png');
    const commaIdx = dataUrl.indexOf(',');
    if (commaIdx !== -1 && typeof atob === 'function') {
      const bin = atob(dataUrl.slice(commaIdx + 1));
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) {
        out[i] = bin.charCodeAt(i);
      }
      return out;
    }
  }
  throw new Error('Failed to encode rendered 2D canvas into PNG bytes.');
}

export function downloadDiagramSvg(svgMarkup, filename = 'kite_2d_diagram.svg') {
  if (typeof Blob === 'undefined' || typeof URL === 'undefined' || typeof document === 'undefined') {
    return false;
  }
  const blob = new Blob([svgMarkup], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body?.appendChild?.(a);
  a.click();
  a.remove?.();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return true;
}

export async function downloadDiagramPng(svgMarkup, filename = 'kite_2d_diagram.png', scale = 3) {
  if (typeof Blob === 'undefined' || typeof URL === 'undefined' || typeof document === 'undefined') {
    return false;
  }
  const bytes = await svgMarkupToPngBytes(svgMarkup, scale);
  const pngBlob = new Blob([bytes], { type: 'image/png' });
  const pngUrl = URL.createObjectURL(pngBlob);
  const a = document.createElement('a');
  a.href = pngUrl;
  a.download = filename;
  document.body?.appendChild?.(a);
  a.click();
  a.remove?.();
  setTimeout(() => URL.revokeObjectURL(pngUrl), 1000);
  return true;
}
