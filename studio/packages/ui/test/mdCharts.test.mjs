import test from 'node:test';
import assert from 'node:assert/strict';

import {
  renderMdContactsChartSvg,
  renderMdRgSasaChartSvg,
  renderMdRmsdChartSvg,
  renderMdRmsfChartSvg,
} from '../src/mdCharts.js';

const sampleReport = {
  session_id: 'md_test_1',
  align_mode: 'backbone',
  reference_frame: 0,
  analyzed_frames: 4,
  total_frames: 4,
  stride: 1,
  mean_backbone_rmsd_angstrom: 1.15,
  max_backbone_rmsd_angstrom: 1.85,
  mean_ligand_rmsd_angstrom: 0.72,
  max_ligand_rmsd_angstrom: 1.1,
  mean_rg_angstrom: 16.4,
  mean_sasa_angstrom2: 8420,
  mean_buried_sasa_angstrom2: 520,
  compute_ms: 12,
  frames: [
    { frame_index: 0, step: 0, time_ps: 0, backbone_rmsd_angstrom: 0.0, ligand_rmsd_angstrom: 0.0, rg_angstrom: 16.2, total_sasa_angstrom2: 8380, buried_sasa_angstrom2: 510, hbond_count: 2, metal_coord_count: 4 },
    { frame_index: 1, step: 500, time_ps: 1000, backbone_rmsd_angstrom: 1.1, ligand_rmsd_angstrom: 0.65, rg_angstrom: 16.3, total_sasa_angstrom2: 8410, buried_sasa_angstrom2: 525, hbond_count: 2, metal_coord_count: 4 },
    { frame_index: 2, step: 1000, time_ps: 2000, backbone_rmsd_angstrom: 1.65, ligand_rmsd_angstrom: 1.1, rg_angstrom: 16.6, total_sasa_angstrom2: 8490, buried_sasa_angstrom2: 530, hbond_count: 1, metal_coord_count: 4 },
    { frame_index: 3, step: 1500, time_ps: 3000, backbone_rmsd_angstrom: 1.85, ligand_rmsd_angstrom: 0.9, rg_angstrom: 16.5, total_sasa_angstrom2: 8400, buried_sasa_angstrom2: 515, hbond_count: 2, metal_coord_count: 3 },
  ],
  rmsf: [
    { chain: 'A', res_seq: 10, res_name: 'HIS', code1: 'H', rmsf_angstrom: 0.42, is_pocket: true },
    { chain: 'A', res_seq: 11, res_name: 'CYS', code1: 'C', rmsf_angstrom: 0.95, is_pocket: true },
    { chain: 'A', res_seq: 12, res_name: 'ALA', code1: 'A', rmsf_angstrom: 1.35, is_pocket: false },
  ],
  hbonds: [
    {
      protein_chain: 'A',
      protein_res_seq: 10,
      protein_res_name: 'HIS',
      protein_atom: 'NE2',
      partner_label: 'LIG:B:1',
      partner_atom: 'O1',
      is_ligand_contact: true,
      occupancy_pct: 92.5,
      mean_distance_angstrom: 2.84,
      active_frames: 4,
      total_frames: 4,
    },
  ],
  metals: [
    {
      metal_label: 'ZN:Z:201',
      element: 'ZN',
      mean_coord_number: 3.75,
      coord_numbers: [4, 4, 4, 3],
      donors: [
        {
          donor_label: 'CYS A:11',
          donor_atom: 'SG',
          occupancy_pct: 100.0,
          mean_distance_angstrom: 2.31,
          min_distance_angstrom: 2.25,
          max_distance_angstrom: 2.4,
        },
      ],
    },
  ],
};

test('mdCharts renders empty states gracefully when report is null', () => {
  for (const fn of [
    renderMdRmsdChartSvg,
    renderMdRmsfChartSvg,
    renderMdRgSasaChartSvg,
    renderMdContactsChartSvg,
  ]) {
    const svg = fn(null, { width: 640, height: 180 });
    assert.ok(svg.startsWith('<svg '), 'Expected SVG root tag');
    assert.ok(svg.includes('width="640" height="180" viewBox="0 0 640 180"'));
    assert.ok(svg.includes('#ffffff'));
  }
});

test('renderMdRmsdChartSvg renders ns axis for >2000 ps, cursor line, ligand curve, and clickable frame columns', () => {
  const svg = renderMdRmsdChartSvg(sampleReport, { activeFrame: 2, width: 760, height: 188 });
  assert.ok(svg.includes('data-md-chart="rmsd"'));
  assert.ok(svg.includes('viewBox="0 0 760 188"'));
  assert.ok(svg.includes('3.00 ns'), 'Expected ns unit scaling when max time > 2000 ps');
  assert.ok(svg.includes('Backbone'));
  assert.ok(svg.includes('Ligand'));
  assert.ok(svg.includes('data-md-cursor="true"'));
  assert.ok(svg.includes('data-md-frame="0"'));
  assert.ok(svg.includes('data-md-frame="2"'));
  assert.ok(svg.includes('data-md-frame="3"'));
});

test('renderMdRmsfChartSvg highlights pocket residues and exposes residue click attributes', () => {
  const svg = renderMdRmsfChartSvg(sampleReport, { selectedResKey: 'A:11', width: 720, height: 180 });
  assert.ok(svg.includes('data-md-chart="rmsf"'));
  assert.ok(svg.includes('Per-Residue Cα RMSF'));
  assert.ok(svg.includes('Pocket 5 Å'));
  assert.ok(svg.includes('data-md-res="A:10" data-md-chain="A" data-md-resseq="10"'));
  assert.ok(svg.includes('data-md-res="A:11" data-md-chain="A" data-md-resseq="11"'));
  assert.ok(svg.includes('3 res'));
});

test('renderMdRgSasaChartSvg renders dual Rg & SASA polylines and active frame cursor', () => {
  const svg = renderMdRgSasaChartSvg(sampleReport, { activeFrame: 1 });
  assert.ok(svg.includes('data-md-chart="rg_sasa"'));
  assert.ok(svg.includes('Radius of Gyration'));
  assert.ok(svg.includes('SASA'));
  assert.ok(svg.includes('data-md-cursor="true"'));
  assert.ok(svg.includes('data-md-frame="1"'));
});

test('renderMdContactsChartSvg renders both H-bond and metal donor occupancy bars with clickable residue targets', () => {
  const svg = renderMdContactsChartSvg(sampleReport);
  assert.ok(svg.includes('data-md-chart="contacts"'));
  assert.ok(svg.includes('H-Bond &amp; Metal Coordination Occupancy'));
  assert.ok(svg.includes('HIS A:10.NE2'));
  assert.ok(svg.includes('ZN:Z:201'));
  assert.ok(svg.includes('data-md-res="A:10"'));
  assert.ok(svg.includes('data-md-res="A:11"'));
});
