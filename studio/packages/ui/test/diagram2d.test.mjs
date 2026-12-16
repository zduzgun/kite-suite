import test from 'node:test';
import assert from 'node:assert/strict';

import { createKiteBridge } from '../../bridge/src/index.js';
import {
  DEFAULT_DIAGRAM_2D_THEME_ID,
  DIAGRAM_2D_THEME_LIST,
  DIAGRAM_2D_THEMES,
  bindInteractionDiagram2dEvents,
  diagramSvgToBytes,
  normalizeSvgMarkupForRaster,
  renderInteractionDiagram2dSvg,
  svgMarkupToPngBytes,
} from '../src/index.js';

function makeSampleDiagramReport() {
  return {
    complex_id: '2HYY',
    ligand_res: 'STI',
    ligand_name: 'Imatinib',
    total_estimated_dg_kcal: -11.4,
    ligand_bounds: [-3.5, -2.5, 3.5, 2.5],
    diagram_bounds: [-7.5, -5.5, 7.5, 5.5],
    ligand_atoms: [
      { index: 0, atom_name: 'C1', elem: 'C', label: '', x: -1.4, y: 0.0, z_depth: 0.1, formal_charge: 0, solvent_exposure: 0.15, in_ring: true, is_aromatic: true, degree: 3 },
      { index: 1, atom_name: 'C2', elem: 'C', label: '', x: -0.7, y: -1.1, z_depth: 0.2, formal_charge: 0, solvent_exposure: 0.1, in_ring: true, is_aromatic: true, degree: 2 },
      { index: 2, atom_name: 'C3', elem: 'C', label: '', x: 0.7, y: -1.1, z_depth: 0.15, formal_charge: 0, solvent_exposure: 0.65, in_ring: true, is_aromatic: true, degree: 2 },
      { index: 3, atom_name: 'O2', elem: 'O', label: 'OH', x: 1.5, y: 0.1, z_depth: -0.2, formal_charge: 0, solvent_exposure: 0.2, in_ring: false, is_aromatic: false, degree: 1 },
      { index: 4, atom_name: 'N1', elem: 'N', label: 'NH', x: -2.4, y: 0.4, z_depth: 0.3, formal_charge: 1, solvent_exposure: 0.25, in_ring: false, is_aromatic: false, degree: 2 },
    ],
    ligand_bonds: [
      { a: 0, b: 1, order: 'aromatic', in_ring: true, is_wedge: false },
      { a: 1, b: 2, order: 'aromatic', in_ring: true, is_wedge: false },
      { a: 2, b: 3, order: 'single', in_ring: false, is_wedge: false },
      { a: 0, b: 4, order: 'single', in_ring: false, is_wedge: true },
    ],
    ligand_rings: [
      { atom_indices: [0, 1, 2], cx: -0.45, cy: -0.73, radius: 1.2, is_aromatic: true },
    ],
    residues: [
      {
        key: 'A:25', chain: 'A', res_seq: 25, ins_code: '', res_name: 'ASP', code1: 'D',
        res_class: 'acidic', is_backbone_contact: false,
        ca_x: 4.5, ca_y: 2.5, tip_x: 3.1, tip_y: 1.3,
        tip_label: 'O', tip_elem: 'O', tip_charge: -1, angle_rad: 0.48,
        estimated_dg_kcal: -3.2, min_distance_angstrom: 2.74,
        sidechain_atoms: [
          { name: 'CA', elem: 'C', label: '', x: 4.5, y: 2.5, formal_charge: 0, is_contact_atom: false },
          { name: 'CB', elem: 'C', label: '', x: 3.9, y: 2.0, formal_charge: 0, is_contact_atom: false },
          { name: 'CG', elem: 'C', label: '', x: 3.5, y: 1.6, formal_charge: 0, is_contact_atom: false },
          { name: 'OD1', elem: 'O', label: 'O', x: 3.1, y: 1.3, formal_charge: 0, is_contact_atom: true },
          { name: 'OD2', elem: 'O', label: 'O⁻', x: 3.7, y: 1.0, formal_charge: -1, is_contact_atom: false },
        ],
        sidechain_bonds: [
          { a: 0, b: 1, order: 'single', in_ring: false },
          { a: 1, b: 2, order: 'single', in_ring: false },
          { a: 2, b: 3, order: 'double', in_ring: false },
          { a: 2, b: 4, order: 'single', in_ring: false },
        ],
        sidechain_rings: [],
      },
      {
        key: 'B:50', chain: 'B', res_seq: 50, ins_code: '', res_name: 'ILE', code1: 'I',
        res_class: 'hydrophobic', is_backbone_contact: true,
        ca_x: -4.2, ca_y: -2.8, tip_x: -2.9, tip_y: -1.8,
        tip_label: 'C', tip_elem: 'C', tip_charge: 0, angle_rad: -2.5,
        estimated_dg_kcal: -1.4, min_distance_angstrom: 3.68,
        sidechain_atoms: [
          { name: 'CA', elem: 'C', label: '', x: -4.2, y: -2.8, formal_charge: 0, is_contact_atom: false },
          { name: 'CB', elem: 'C', label: '', x: -3.5, y: -2.3, formal_charge: 0, is_contact_atom: false },
          { name: 'CG1', elem: 'C', label: '', x: -2.9, y: -1.8, formal_charge: 0, is_contact_atom: true },
        ],
        sidechain_bonds: [
          { a: 0, b: 1, order: 'single', in_ring: false },
          { a: 1, b: 2, order: 'single', in_ring: false },
        ],
        sidechain_rings: [],
      },
    ],
    contacts: [
      {
        id: 'hb_0', kind: 'hydrogen_bond', residue_key: 'A:25', chain: 'A', res_seq: 25,
        res_name: 'ASP', protein_atom: 'OD1', ligand_atom: 'O2', ligand_atom_index: 3,
        ligand_ring_index: null, target_x: 1.5, target_y: 0.1, donor_is_ligand: true,
        distance_angstrom: 2.74, estimated_dg_kcal: -3.2,
        protein_coords_3d: [1.0, 2.0, 3.0], ligand_coords_3d: [0.5, 1.0, 1.5],
      },
      {
        id: 'hy_0', kind: 'hydrophobic', residue_key: 'B:50', chain: 'B', res_seq: 50,
        res_name: 'ILE', protein_atom: 'CD1', ligand_atom: 'C1', ligand_atom_index: 0,
        ligand_ring_index: null, target_x: -1.4, target_y: 0.0, donor_is_ligand: null,
        distance_angstrom: 3.68, estimated_dg_kcal: -1.4,
        protein_coords_3d: [-1.0, -2.0, -3.0], ligand_coords_3d: [-0.5, -1.0, -1.5],
      },
    ],
    ribbon_segments: [
      { chain: 'A', chain_index: 0, residue_keys: ['A:25'], start_res_seq: 25, end_res_seq: 25 },
      { chain: 'B', chain_index: 1, residue_keys: ['B:50'], start_res_seq: 50, end_res_seq: 50 },
    ],
    sequence_gaps: [],
    residue_links: [
      {
        id: 'rl_sb_0',
        kind: 'salt_bridge',
        from_residue_key: 'A:25',
        to_residue_key: 'B:50',
        from_atom: 'OD2',
        to_atom: 'CG1',
        distance_angstrom: 2.82,
        is_backbone: false,
      },
    ],
    hidden_partner_count: 6,
    water_bridges: [
      {
        key: 'B:308',
        chain: 'B',
        res_seq: 308,
        x: 0.4,
        y: 2.8,
        angle_rad: 1.4,
        ligand_contacts: [
          { ligand_atom: 'O2', ligand_atom_index: 3, target_x: 1.5, target_y: 0.1, distance_angstrom: 2.68 },
        ],
        protein_contacts: [
          { residue_key: 'A:50', chain: 'A', res_seq: 50, res_name: 'ILE', protein_atom: 'N', distance_angstrom: 3.11 },
        ],
        coords_3d: [0.4, 2.0, -1.1],
      },
    ],
  };
}

test('all 5 V1 themes render flat 2D chemistry, explicit chains, water bridges, and >=12px fonts', () => {
  assert.equal(DIAGRAM_2D_THEME_LIST.length, 5);
  assert.ok(DIAGRAM_2D_THEMES[DEFAULT_DIAGRAM_2D_THEME_ID]);

  const sample = makeSampleDiagramReport();
  for (const theme of DIAGRAM_2D_THEME_LIST) {
    const svg = renderInteractionDiagram2dSvg(sample, {
      themeId: theme.id,
      idPrefix: `test-${theme.id}`,
      distanceMode: 'polar',
    });
    assert.ok(svg.startsWith('<svg '), `${theme.id} should return <svg>`);
    assert.ok(svg.endsWith('</svg>'), `${theme.id} should close </svg>`);
    assert.ok(svg.includes(`id="test-${theme.id}-lc"`), `${theme.id} should scope gradient IDs`);
    assert.ok(svg.includes(`url(#test-${theme.id}-pw)`), `${theme.id} should scope url(#) refs`);
    assert.ok(!svg.includes('NaN'), `${theme.id} must not emit NaN coordinates`);
    assert.ok(svg.includes('Asp25 (A)'), `${theme.id} should show explicit chain ID in multi-chain mode`);
    assert.ok(svg.includes('O⁻'), `${theme.id} should render real R-group heteroatom O⁻`);
    assert.ok(svg.includes('stroke-width="1.75"'), `${theme.id} should render R-group double bonds`);
    assert.ok(svg.includes('>2.7<'), `${theme.id} should show frameless 1-decimal polar distance`);
    assert.ok(!svg.includes('>3.7<'), `${theme.id} must hide vdW distance in polar default`);
    assert.ok(svg.includes('r="3.4"'), `${theme.id} should render slim C-alpha joint dot`);
    assert.ok(svg.includes('kite-d2-water-node') && svg.includes('Ile50 (A)'), `${theme.id} should render bridging water node and unplaced partner pill`);
    assert.ok(!svg.includes('kite-d2-reslink"'), `${theme.id} must hide Pocket links by default`);
    assert.ok(svg.includes('+6 contacts'), `${theme.id} should surface hidden partner count in legend`);
    assert.ok(svg.includes('H-Bond') && svg.includes('Water') && svg.includes('Dist: Å'), `${theme.id} should render English legend labels`);
    assert.ok(!svg.includes('H-Bağı'), `${theme.id} must not contain Turkish legend labels`);
    assert.ok(!svg.includes('Filtrele'), `${theme.id} should use compact 1-row auto-pruned legend`);

    // Assert every SVG font-size is >= 12px
    const fontMatches = [...svg.matchAll(/font-size="([0-9.]+)"/g)];
    assert.ok(fontMatches.length >= 6);
    for (const m of fontMatches) {
      assert.ok(Number(m[1]) >= 12, `Found sub-12px font (${m[1]}) in theme ${theme.id}`);
    }
  }
});

test('backbone arrows follow residue order when the pocket angles double back', () => {
  const report = makeSampleDiagramReport();
  const template = report.residues[0];
  report.residues = [
    { ...template, key: 'A:315', res_seq: 315, res_name: 'THR', ca_x: -1.7, ca_y: 3.5 },
    { ...template, key: 'A:317', res_seq: 317, res_name: 'PHE', ca_x: -5, ca_y: -0.6 },
    { ...template, key: 'A:318', res_seq: 318, res_name: 'MET', ca_x: -4.4, ca_y: 1.7 },
  ];
  report.ribbon_segments = [{
    chain: 'A',
    chain_index: 0,
    residue_keys: ['A:315', 'A:317', 'A:318'],
    start_res_seq: 315,
    end_res_seq: 318,
  }];

  const svg = renderInteractionDiagram2dSvg(report);
  const ribbon = svg.match(/<g class="kite-d2-ribbon"[^>]*><path[^>]*><path d="([^"]+)"/);
  const lastJoint = svg.match(/class="kite-d2-res-node" data-res-key="A:318"[^>]*>[\s\S]*?<circle cx="[^"]+" cy="([^"]+)" r="3\.4"/);
  assert.ok(ribbon && lastJoint);
  const vertices = [...ribbon[1].matchAll(/[ML] (-?[\d.]+) (-?[\d.]+)/g)];
  assert.ok(vertices.length > 3);
  // The arrow tip is the middle vertex, between the two equal-length ribbon edges.
  const tip = vertices[Math.floor(vertices.length / 2)];
  assert.ok(Number(tip[2]) > Number(lastJoint[1]), 'Arrow should continue from Phe317 past Met318');
});

test('distance modes (off/polar/all), pinning, Pocket links, and export pruning work deterministically', () => {
  const sample = makeSampleDiagramReport();
  const upperOff = renderInteractionDiagram2dSvg(sample, {
    labelConfig: { format: 'upper3_num' },
    distanceMode: 'off',
    pinnedContactIds: ['hy_0'],
    isExport: true,
  });
  assert.ok(upperOff.includes('ASP25 (A)'));
  assert.ok(!upperOff.includes('>2.7<'), 'Polar distance hidden in off mode when unpinned');
  assert.ok(upperOff.includes('>3.7<'), 'Pinned hydrophobic distance overrides off mode');
  assert.ok(!upperOff.includes('kite-d2-leg-filter'), 'Export SVG disables interactive legend buttons');

  const allWithLinks = renderInteractionDiagram2dSvg(sample, {
    labelConfig: { format: 'chain_title3_num' },
    distanceMode: 'all',
    showPocketLinks: true,
    selectedResidueKey: 'A:25',
  });
  assert.ok(allWithLinks.includes('A:Asp25'));
  assert.ok(!allWithLinks.includes('A:Asp25 (A)'), 'chain_ format does not duplicate chain suffix');
  assert.ok(allWithLinks.includes('#0b63ce'));
  assert.ok(allWithLinks.includes('>3.7<'), 'vdW distance rendered in all mode');
  assert.ok(allWithLinks.includes('kite-d2-reslink"'), 'Pocket links layer rendered when toggled on');
  assert.ok(allWithLinks.includes('Salt (±)'), 'Salt bridge legend item included when pocket link active');
});

test('StaticFallbackTransport.getInteractionDiagram2d generates real 2HYY report cleanly', async () => {
  const bridge = createKiteBridge();
  const report = await bridge.getInteractionDiagram2d('2HYY');
  assert.equal(report.complex_id, '2HYY');
  assert.equal(report.ligand_res, 'STI');
  assert.equal(report.ligand_atoms.length, 37);
  assert.ok(report.residues.length >= 4);
  assert.ok(report.contacts.length >= 4);
  assert.ok(report.ligand_rings.length >= 2);
  assert.ok(Array.isArray(report.residue_links));
  assert.ok(Array.isArray(report.water_bridges));
  const svg = renderInteractionDiagram2dSvg(report, { themeId: 'cell-botanical' });
  assert.ok(svg.includes('<svg') && !svg.includes('NaN'));
  assert.equal(typeof bindInteractionDiagram2dEvents, 'function');
});

test('SVG export emits explicit pixel dimensions and normalizeSvgMarkupForRaster fixes responsive SVGs', () => {
  const sample = makeSampleDiagramReport();
  const exportSvg = renderInteractionDiagram2dSvg(sample, { isExport: true });
  assert.ok(exportSvg.includes('width="820" height="356"'));
  assert.ok(!exportSvg.includes('width="100%"'));

  const interactiveSvg = renderInteractionDiagram2dSvg(sample, { isExport: false });
  assert.ok(interactiveSvg.includes('width="100%"'));
  const normalized = normalizeSvgMarkupForRaster(interactiveSvg);
  assert.equal(normalized.width, 820);
  assert.equal(normalized.height, 356);
  assert.ok(normalized.svg.includes('width="820" height="356"'));
  assert.ok(!normalized.svg.includes('width="100%"'));
  assert.ok(!normalized.svg.includes('height:auto'));

  const bytes = diagramSvgToBytes(exportSvg);
  assert.ok(bytes instanceof Uint8Array);
  assert.equal(new TextDecoder().decode(bytes), exportSvg);
});

test('svgMarkupToPngBytes rasterizes at 3x scale via data URL and extracts PNG bytes', async () => {
  const sample = makeSampleDiagramReport();
  const interactiveSvg = renderInteractionDiagram2dSvg(sample, { isExport: false });

  const prevImage = globalThis.Image;
  const prevDocument = globalThis.document;
  const drawn = [];
  const fakePngBytes = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 0, 1, 2]);
  let loadedSrc = '';

  class FakeImage {
    set src(val) {
      loadedSrc = String(val);
      queueMicrotask(() => this.onload?.());
    }
  }
  const fakeCanvas = {
    width: 0,
    height: 0,
    getContext() {
      return {
        imageSmoothingEnabled: false,
        imageSmoothingQuality: 'low',
        drawImage(im, x, y, w, h) {
          drawn.push({ im, x, y, w, h });
        },
      };
    },
    toBlob(cb) {
      cb({ arrayBuffer: async () => fakePngBytes.buffer.slice(0) });
    },
  };

  globalThis.Image = FakeImage;
  globalThis.document = {
    createElement(tag) {
      assert.equal(tag, 'canvas');
      return fakeCanvas;
    },
  };

  try {
    const out = await svgMarkupToPngBytes(interactiveSvg, 3);
    assert.ok(loadedSrc.startsWith('data:image/svg+xml;charset=utf-8,'));
    const decodedSvg = decodeURIComponent(loadedSrc.slice('data:image/svg+xml;charset=utf-8,'.length));
    assert.ok(decodedSvg.includes('width="820" height="356"'));
    assert.equal(fakeCanvas.width, 2460);
    assert.equal(fakeCanvas.height, 1068);
    assert.equal(drawn.length, 1);
    assert.deepEqual(drawn[0].w, 2460);
    assert.deepEqual(drawn[0].h, 1068);
    assert.deepEqual(Array.from(out), Array.from(fakePngBytes));
  } finally {
    globalThis.Image = prevImage;
    globalThis.document = prevDocument;
  }
});

test('triple bonds render three parallel strokes and two-residue ribbons form curved paths without NaN', () => {
  const report = makeSampleDiagramReport();
  report.ligand_atoms = [
    { index: 0, atom_name: 'C1', elem: 'C', label: '', x: -1.4, y: 0, formal_charge: 0, solvent_exposure: 0.4, in_ring: false, is_aromatic: false, degree: 2 },
    { index: 1, atom_name: 'C2', elem: 'C', label: '', x: 0.0, y: 0, formal_charge: 0, solvent_exposure: 0.5, in_ring: false, is_aromatic: false, degree: 1 },
    { index: 2, atom_name: 'O1', elem: 'O', label: 'O', x: -2.6, y: 0.8, formal_charge: 0, solvent_exposure: 0.3, in_ring: false, is_aromatic: false, degree: 1 },
  ];
  report.ligand_bonds = [
    { a: 0, b: 1, order: 'triple', in_ring: false, is_wedge: false },
    { a: 0, b: 2, order: 'double', in_ring: false, is_wedge: false },
  ];
  report.ligand_rings = [];
  const tRes = report.residues[0];
  report.residues = [
    { ...tRes, key: 'A:10', res_seq: 10, res_name: 'ALA', ca_x: -4.0, ca_y: 3.0 },
    { ...tRes, key: 'A:12', res_seq: 12, res_name: 'VAL', ca_x: 4.0, ca_y: 3.0 },
  ];
  report.ribbon_segments = [{
    chain: 'A',
    chain_index: 0,
    residue_keys: ['A:10', 'A:12'],
    start_res_seq: 10,
    end_res_seq: 12,
  }];

  const svg = renderInteractionDiagram2dSvg(report);
  assert.ok(!svg.includes('NaN'));
  const ligLayer = svg.match(/<g class="kite-d2-ligand-layer">([\s\S]*?)<\/g><g class="kite-d2-residues-layer">/);
  assert.ok(ligLayer);
  const tripleLines = [...ligLayer[1].matchAll(/stroke-width="1\.55"/g)];
  const doubleLines = [...ligLayer[1].matchAll(/stroke-width="2\.1"/g)];
  assert.equal(tripleLines.length, 3, 'Triple bond must render exactly 3 parallel lines');
  assert.equal(doubleLines.length, 2, 'Double bond must render exactly 2 parallel lines');
  assert.ok(svg.includes('<g class="kite-d2-ribbon"'));
});

test('occluded orphan water bridges are omitted while unobstructed protein-linked waters render cleanly', () => {
  const report = makeSampleDiagramReport();
  report.ligand_atoms = [
    { index: 0, atom_name: 'N1', elem: 'N', label: 'NH', x: 0.0, y: 0.0, formal_charge: 0, solvent_exposure: 0.5, in_ring: false, is_aromatic: false, degree: 2 },
    { index: 1, atom_name: 'C1', elem: 'C', label: '', x: 2.2, y: 0.0, formal_charge: 0, solvent_exposure: 0.5, in_ring: false, is_aromatic: false, degree: 1 },
  ];
  report.ligand_bonds = [{ a: 0, b: 1, order: 'single', in_ring: false, is_wedge: false }];
  report.ligand_rings = [];
  const tRes = report.residues[0];
  report.residues = [
    { ...tRes, key: 'A:10', res_seq: 10, res_name: 'ASP', ca_x: 0.0, ca_y: 4.5, tip_x: 0.0, tip_y: 4.5, sidechain_atoms: [] },
    { ...tRes, key: 'A:20', res_seq: 20, res_name: 'GLU', ca_x: 6.0, ca_y: 4.5, tip_x: 6.0, tip_y: 4.5, sidechain_atoms: [] },
  ];
  report.ribbon_segments = [];
  report.water_bridges = [
    {
      key: 'A:501',
      chain: 'A',
      res_seq: 501,
      x: 0.0,
      y: -4.0,
      angle_rad: -Math.PI / 2,
      ligand_contacts: [{ ligand_atom: 'N1', ligand_atom_index: 0, target_x: 0.0, target_y: 0.0, distance_angstrom: 2.8 }],
      protein_contacts: [{ residue_key: 'A:10', chain: 'A', res_seq: 10, res_name: 'ASP', protein_atom: 'CA', distance_angstrom: 2.9 }],
    },
    {
      key: 'A:502',
      chain: 'A',
      res_seq: 502,
      x: 4.5,
      y: 3.5,
      angle_rad: 0.6,
      ligand_contacts: [{ ligand_atom: 'N1', ligand_atom_index: 0, target_x: 0.0, target_y: 0.0, distance_angstrom: 2.9 }],
      protein_contacts: [{ residue_key: 'A:20', chain: 'A', res_seq: 20, res_name: 'GLU', protein_atom: 'CA', distance_angstrom: 2.7 }],
    },
  ];

  const svg = renderInteractionDiagram2dSvg(report);
  assert.ok(!svg.includes('data-water-key="A:501"'), 'Water bridge with all protein paths blocked behind ligand atoms must not render dangling');
  const clearWater = svg.match(/<g class="kite-d2-water-node[^>]*data-water-key="A:502"[^>]*>([\s\S]*?)<\/g>/);
  assert.ok(clearWater, 'Unobstructed water bridge A:502 must render');
  const dashes = [...clearWater[1].matchAll(/<line /g)];
  assert.equal(dashes.length, 2, 'Unobstructed water bridge must draw both ligand and protein dashed lines');
});

test('external water-bridge partner pill avoids overlapping its own water circle and residue pills', () => {
  const report = makeSampleDiagramReport();
  report.water_bridges = [
    {
      key: 'A:601',
      chain: 'A',
      res_seq: 601,
      x: -3.2,
      y: 0.0,
      angle_rad: Math.PI,
      ligand_contacts: [
        { ligand_atom: 'N1', ligand_atom_index: 4, target_x: -2.4, target_y: 0.4, distance_angstrom: 2.8 },
      ],
      protein_contacts: [
        { residue_key: 'A:166', chain: 'A', res_seq: 166, res_name: 'ASP', protein_atom: 'OD1', distance_angstrom: 2.7 },
        { residue_key: 'A:184', chain: 'A', res_seq: 184, res_name: 'ASP', protein_atom: 'OD2', distance_angstrom: 2.9 },
      ],
    },
  ];

  const svg = renderInteractionDiagram2dSvg(report, {
    distanceMode: 'polar',
    showWaterBridges: true,
  });

  const waterMatch = svg.match(
    /<g class="kite-d2-water-node[^>]*data-water-key="A:601"[\s\S]*?<circle cx="([^"]+)" cy="([^"]+)" r="10\.5"/
  );
  assert.ok(waterMatch, 'Water circle (W) must render for A:601');
  const wx = Number(waterMatch[1]);
  const wy = Number(waterMatch[2]);
  const waterBox = { x: wx - 11, y: wy - 11, w: 22, h: 22 };

  const extMatch = svg.match(
    /<g class="kite-d2-water-bridge-res[^>]*transform="translate\(([^,]+),([^)]+)\)"[^>]*><rect x="([^"]+)" y="-10" width="([^"]+)" height="20"/
  );
  assert.ok(extMatch, 'External water-bridge partner pill must render');
  const ex = Number(extMatch[1]);
  const ey = Number(extMatch[2]);
  const ew = Number(extMatch[4]);
  const extBox = { x: ex - ew * 0.5, y: ey - 10, w: ew, h: 20 };

  const overlaps = (a, b) =>
    a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;

  assert.ok(!overlaps(extBox, waterBox), 'External water-bridge pill must not overlap its own (W) circle');

  const resMatches = [
    ...svg.matchAll(
      /<g class="kite-d2-res-node"[\s\S]*?<g transform="translate\(([^,]+),([^)]+)\)">[\s\S]*?<rect x="[^"]+" y="-11" width="([^"]+)" height="22"/g
    ),
  ];
  assert.equal(resMatches.length, 2, 'Expected two residue pills');
  for (const rm of resMatches) {
    const rx = Number(rm[1]);
    const ry = Number(rm[2]);
    const rw = Number(rm[3]);
    const resBox = { x: rx - rw * 0.5, y: ry - 11, w: rw, h: 22 };
    assert.ok(!overlaps(extBox, resBox), 'External water-bridge pill must not overlap any residue pill');
  }
});
