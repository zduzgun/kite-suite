import test from 'node:test';
import assert from 'node:assert/strict';

import {
  AffinityMode,
  AffinityMsaMode,
  ApexBinaryTier,
  ApexPipeline,
  ApexScoreMode,
  AtomSourceKind,
  BatchExportFormat,
  BatchJobStatus,
  CofactorRetention,
  ComputeDevice,
  ExecutionProfile,
  ExperimentalActivityUnit,
  ExternalBinaryProtocol,
  ExternalDockerDriver,
  FlexibleSideChainMode,
  KiteBridge,
  KiteErrorCode,
  KiteProfile,
  KiteStudioError,
  LigandFormat,
  MdAlignMode,
  MdExportKind,
  MdFormat,
  MdTrajectoryPolicy,
  MeasurementKind,
  MetalRetention,
  PROFILE_ENGINE_PRESETS,
  PocketFormat,
  ProtonationMode,
  ReceptorFormat,
  ReproducibilityGrade,
  ScoringFunction,
  SecondaryStructureKind,
  SuperposeMode,
  WaterRetention,
  applyProfilePreset,
  createDefaultDockingConfig,
  createDefaultPrepConfig,
  normalizeAffinityConfig,
  normalizeBatchDockingSpec,
  normalizeBridgeError,
  normalizeDockingSpec,
  normalizeMdAnalyzeRequest,
  normalizeMeasureGeometryRequest,
  normalizeMolecularSurfaceRequest,
  normalizeMultiProteinBatchSpec,
  normalizeSuperposeRequest,
  validateBatchDockingSpecClient,
  validateDockingSpecClient,
  validateMeasureGeometryRequestClient,
  validateMultiProteinBatchSpecClient,
  validateSuperposeRequestClient,
} from '../src/index.js';

test('defaults and PROFILE_ENGINE_PRESETS match M1 contract', () => {
  const prep = createDefaultPrepConfig();
  assert.equal(prep.water_retention, WaterRetention.StripBulk);
  assert.equal(prep.cofactor_retention, CofactorRetention.RetainAll);
  assert.equal(prep.metal_retention, MetalRetention.RetainAndCoordinate);
  assert.equal(prep.protonation_mode, ProtonationMode.PhysiologicalPh74);
  assert.deepEqual(prep.flexible_side_chains, {
    mode: FlexibleSideChainMode.Rigid,
    residues: [],
    max_residues: 4,
  });
  assert.deepEqual(prep.ligand, {
    strip_explicit_h: true,
    assign_partial_charges: true,
    allow_torsion_sampling: true,
  });

  const cfg = createDefaultDockingConfig();
  assert.equal(cfg.pipeline, ApexPipeline.Dock);
  assert.equal(cfg.ligand_id, null);
  assert.equal(cfg.num_modes, 10);
  assert.equal(cfg.export_all_poses, false);
  assert.equal(cfg.exhaustiveness, 8);
  assert.equal(cfg.seed, 42);
  assert.equal(cfg.profile, KiteProfile.Apex);
  assert.deepEqual(cfg.search, {
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: true,
    kite_ga_chemplp: true,
  });
  assert.equal(cfg.scoring.scoring_function, ScoringFunction.ApexConsensus);
  assert.equal(cfg.scoring.vdw_dispersion, true);
  assert.equal(cfg.scoring.hbond, true);
  assert.equal(cfg.scoring.hydrophobic, true);
  assert.equal(cfg.scoring.electrostatic, true);
  assert.equal(cfg.scoring.metal_coordination, true);
  assert.equal(cfg.scoring.torsional_penalty, true);
  assert.equal(cfg.runtime.threads, 0);
  assert.equal(cfg.runtime.resources_pct, 80);
  assert.equal(cfg.runtime.compute_device, ComputeDevice.Auto);
  assert.equal(cfg.runtime.use_calibration, false);
  assert.equal(cfg.execution.profile, ExecutionProfile.Auto);
  assert.equal(cfg.execution.kite_bin_path, null);
  assert.equal(cfg.execution.protocol, ExternalBinaryProtocol.KiteCli);
  assert.equal(cfg.execution.timeout_secs, 600);
  assert.equal(cfg.execution.pocket_format, PocketFormat.BoxJson);
  assert.equal(ApexScoreMode.Score, 'score');

  assert.deepEqual(PROFILE_ENGINE_PRESETS[KiteProfile.Hop], {
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: false,
    gnina_physics_search: false,
    kite_ga_chemplp: false,
  });
  assert.deepEqual(PROFILE_ENGINE_PRESETS[KiteProfile.Cruise], {
    kite3_grid_lbfgs: false,
    qvina_mc_bfgs: true,
    gnina_physics_search: false,
    kite_ga_chemplp: true,
  });
  assert.deepEqual(PROFILE_ENGINE_PRESETS[KiteProfile.Soar], {
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: false,
    kite_ga_chemplp: true,
  });
  assert.deepEqual(PROFILE_ENGINE_PRESETS[KiteProfile.Apex], {
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: true,
    kite_ga_chemplp: true,
  });

  const beforeProfile = cfg.profile;
  const cruiseCfg = applyProfilePreset(cfg, KiteProfile.Cruise);
  assert.equal(cfg.profile, beforeProfile, 'applyProfilePreset must not mutate input');
  assert.equal(cruiseCfg.profile, KiteProfile.Cruise);
  assert.deepEqual(cruiseCfg.search, PROFILE_ENGINE_PRESETS[KiteProfile.Cruise]);

  const hopCfg = applyProfilePreset(cruiseCfg, 'HOP');
  assert.equal(hopCfg.profile, KiteProfile.Hop);
  assert.deepEqual(hopCfg.search, PROFILE_ENGINE_PRESETS[KiteProfile.Hop]);
});

test('normalizeDockingSpec preserves legacy fields, maps gpu to cuda, and keeps canonical profiles', () => {
  const legacyNormalized = normalizeDockingSpec({
    complexId: '3HTB',
    ligandId: 'lig_1',
    gridBox: {
      center: [10, 20, 30],
      size: [18, 18, 18],
      paddingAngstrom: 5.5,
    },
    numModes: 12,
    exhaustiveness: 16,
    seed: 123,
    runtime: { computeDevice: 'gpu' },
    execution: { pocketFormat: 'config_txt' },
  });

  assert.equal(legacyNormalized.complex_id, '3HTB');
  assert.equal(legacyNormalized.ligand_id, 'lig_1');
  assert.deepEqual(legacyNormalized.grid_box, {
    center: [10, 20, 30],
    size: [18, 18, 18],
    padding_angstrom: 5.5,
  });
  assert.equal(legacyNormalized.num_modes, 12);
  assert.equal(legacyNormalized.exhaustiveness, 16);
  assert.equal(legacyNormalized.seed, 123);
  assert.equal(legacyNormalized.profile, KiteProfile.Apex);
  assert.equal(legacyNormalized.runtime.compute_device, ComputeDevice.Cuda);
  assert.equal(legacyNormalized.execution.pocket_format, PocketFormat.ConfigTxt);
  assert.deepEqual(legacyNormalized.search, PROFILE_ENGINE_PRESETS[KiteProfile.Apex]);

  // Named presets always enforce canonical KITE CLI engine composition without switching to 'custom'
  const preservedHop = normalizeDockingSpec({
    complex_id: '2HYY',
    profile: KiteProfile.Hop,
    search: {
      kite3_grid_lbfgs: false,
      qvina_mc_bfgs: true,
      gnina_physics_search: true,
      kite_ga_chemplp: true,
    },
  });
  assert.equal(preservedHop.profile, KiteProfile.Hop);
  assert.deepEqual(preservedHop.search, PROFILE_ENGINE_PRESETS[KiteProfile.Hop]);
});

test('normalizeDockingSpec never silently clamps out-of-range values and validateDockingSpecClient rejects them', () => {
  const invalidCases = [
    {
      label: 'num_modes: 0',
      patch: { num_modes: 0 },
      assertNormalized: (s) => assert.equal(s.num_modes, 0),
      expectedCode: KiteErrorCode.InvalidDockingConfig,
      expectedField: 'num_modes',
    },
    {
      label: 'num_modes: 501',
      patch: { num_modes: 501 },
      assertNormalized: (s) => assert.equal(s.num_modes, 501),
      expectedCode: KiteErrorCode.InvalidDockingConfig,
      expectedField: 'num_modes',
    },
    {
      label: 'profile: custom',
      patch: { profile: KiteProfile.Custom },
      assertNormalized: (s) => assert.equal(s.profile, KiteProfile.Custom),
      expectedCode: KiteErrorCode.InvalidDockingConfig,
      expectedField: 'profile',
    },
    {
      label: 'execution.profile: builtin_apex',
      patch: { execution: { profile: ExecutionProfile.BuiltinApex } },
      assertNormalized: (s) => assert.equal(s.execution.profile, ExecutionProfile.BuiltinApex),
      expectedCode: KiteErrorCode.InvalidDockingConfig,
      expectedField: 'execution.profile',
    },
    {
      label: 'pipeline: invalid',
      patch: { pipeline: 'legacy_builtin' },
      assertNormalized: (s) => assert.equal(s.pipeline, 'legacy_builtin'),
      expectedCode: KiteErrorCode.InvalidDockingConfig,
      expectedField: 'pipeline',
    },
    {
      label: 'prepared_inputs unpaired vina_pdbqt',
      patch: {
        prepared_inputs: { vina_receptor_pdbqt: { filename: 'rec.pdbqt', content: 'ATOM 1' } },
      },
      assertNormalized: (s) => assert.ok(s.prepared_inputs.vina_receptor_pdbqt),
      expectedCode: KiteErrorCode.InvalidDockingConfig,
      expectedField: 'prepared_inputs',
    },
    {
      label: 'runtime.threads: 999',
      patch: { runtime: { threads: 999 } },
      assertNormalized: (s) => assert.equal(s.runtime.threads, 999),
      expectedCode: KiteErrorCode.InvalidDockingConfig,
      expectedField: 'runtime.threads',
    },
    {
      label: 'grid_box.size: [0, 20, 20]',
      patch: { grid_box: { center: [0, 0, 0], size: [0, 20, 20], padding_angstrom: 4 } },
      assertNormalized: (s) => assert.deepEqual(s.grid_box.size, [0, 20, 20]),
      expectedCode: KiteErrorCode.InvalidGridBox,
      expectedField: 'grid_box',
    },
    {
      label: 'grid_box.size: [201, 20, 20]',
      patch: { grid_box: { center: [0, 0, 0], size: [201, 20, 20], padding_angstrom: 4 } },
      assertNormalized: (s) => assert.deepEqual(s.grid_box.size, [201, 20, 20]),
      expectedCode: KiteErrorCode.InvalidGridBox,
      expectedField: 'grid_box',
    },
  ];

  // export_all_poses: true permits num_modes beyond 500
  assert.doesNotThrow(() =>
    validateDockingSpecClient(
      normalizeDockingSpec({ complex_id: '2HYY', export_all_poses: true, num_modes: 1000 })
    )
  );

  for (const tc of invalidCases) {
    const normalized = normalizeDockingSpec({ complex_id: '2HYY', ...tc.patch });
    tc.assertNormalized(normalized);
    assert.throws(
      () => validateDockingSpecClient(normalized),
      (err) => {
        assert.ok(err instanceof KiteStudioError, `${tc.label}: expected KiteStudioError`);
        assert.equal(err.code, tc.expectedCode, `${tc.label}: unexpected code`);
        assert.equal(err.field, tc.expectedField, `${tc.label}: unexpected field`);
        return true;
      }
    );
  }
});

test('normalizeBridgeError handles Tauri objects, HTTP error JSON, and string payloads', () => {
  const tauriErr = normalizeBridgeError({
    code: KiteErrorCode.UnavailableKiteBinary,
    message: 'KITE binary missing on disk',
    field: 'execution.kite_bin_path',
    detail: 'ENOENT C:\\missing\\kite.exe',
  });
  assert.ok(tauriErr instanceof KiteStudioError);
  assert.equal(tauriErr.code, KiteErrorCode.UnavailableKiteBinary);
  assert.equal(tauriErr.message, 'KITE binary missing on disk');
  assert.equal(tauriErr.field, 'execution.kite_bin_path');
  assert.equal(tauriErr.detail, 'ENOENT C:\\missing\\kite.exe');
  assert.equal(tauriErr.status, null);

  const httpErr = normalizeBridgeError(
    {
      error: {
        code: KiteErrorCode.InvalidGridBox,
        message: 'grid_box.size[0] must be > 0',
        field: 'grid_box',
        detail: 'axis x = 0',
      },
    },
    400
  );
  assert.ok(httpErr instanceof KiteStudioError);
  assert.equal(httpErr.code, KiteErrorCode.InvalidGridBox);
  assert.equal(httpErr.message, 'grid_box.size[0] must be > 0');
  assert.equal(httpErr.field, 'grid_box');
  assert.equal(httpErr.detail, 'axis x = 0');
  assert.equal(httpErr.status, 400);

  const jsonStringErr = normalizeBridgeError(
    JSON.stringify({
      error: {
        code: KiteErrorCode.UnsupportedComputeDevice,
        message: 'GPU unsupported',
        field: 'runtime.compute_device',
      },
    }),
    422
  );
  assert.ok(jsonStringErr instanceof KiteStudioError);
  assert.equal(jsonStringErr.code, KiteErrorCode.UnsupportedComputeDevice);
  assert.equal(jsonStringErr.field, 'runtime.compute_device');
  assert.equal(jsonStringErr.status, 422);

  const bracketErr = normalizeBridgeError('[NO_SEARCH_ENGINES_SELECTED] Enable at least one engine');
  assert.ok(bracketErr instanceof KiteStudioError);
  assert.equal(bracketErr.code, KiteErrorCode.NoSearchEnginesSelected);
  assert.equal(bracketErr.message, 'Enable at least one engine');
});

test('KiteBridge StaticFallbackTransport capabilities, prep, wholeReceptorGridBox, and no built-in poses', async () => {
  const bridge = new KiteBridge();
  assert.equal(bridge.transportKind, 'vite-static');

  const caps = await bridge.getDockingCapabilities();
  assert.deepEqual(caps.profiles, ['hop', 'cruise', 'soar', 'apex']);
  assert.equal(caps.builtin_apex, false);
  assert.ok(caps.search_engines.includes('kite3'));
  assert.ok(caps.search_engines.includes('kite_ga'));
  assert.ok(caps.scoring_functions.includes(ScoringFunction.ApexConsensus));
  assert.ok(caps.compute_devices.includes(ComputeDevice.Cuda));
  assert.ok(caps.execution_profiles.includes(ExecutionProfile.ExternalBinary));
  assert.ok(!caps.execution_profiles.includes(ExecutionProfile.BuiltinApex));
  assert.ok(caps.pipelines.includes('gnina_original'));
  assert.equal(caps.profiles_detail.length, 4);
  assert.ok(caps.water_retention_modes.includes(WaterRetention.RetainAll));
  assert.ok(caps.protonation_modes.includes(ProtonationMode.PhysiologicalPh74));
  assert.ok(caps.detected_cpu_cores >= 1);

  const prepRetainAll = await bridge.getReceptorPrep('2HYY', {
    ...createDefaultPrepConfig(),
    water_retention: WaterRetention.RetainAll,
    cofactor_retention: CofactorRetention.StripAll,
    protonation_mode: ProtonationMode.AcidicPh55,
    flexible_side_chains: {
      mode: FlexibleSideChainMode.ExplicitResidues,
      residues: ['A:318'],
      max_residues: 4,
    },
  });
  assert.equal(prepRetainAll.complex_id, '2HYY');
  assert.equal(prepRetainAll.retained_waters, prepRetainAll.water_count);
  assert.deepEqual(prepRetainAll.retained_cofactors, []);
  assert.equal(prepRetainAll.protonation_mode, ProtonationMode.AcidicPh55);
  assert.deepEqual(prepRetainAll.flexible_residues, ['A:318']);

  const autoBox = await bridge.autoGridBox('2HYY', 4.0);
  const blindBox = await bridge.wholeReceptorGridBox('2HYY', 4.0);
  assert.ok(blindBox.size[0] >= autoBox.size[0]);
  assert.ok(blindBox.size.every((s) => s >= 12.0 && s <= 200.0));

  for (const call of [
    () => bridge.runDockingJob({ complex_id: '2HYY', profile: KiteProfile.Hop, num_modes: 10 }),
    () => bridge.runApexDoctor({}),
    () => bridge.runApexCalibrate({}),
    () => bridge.runApexScore({ complex_id: '2HYY' }),
    () => bridge.runApexTypeRaw({ complex_id: '2HYY' }),
    () => bridge.runApexVerifyScores({ expected_json: '{}', actual_json: '{}' }),
    () => bridge.getApexCitations({}),
    () => bridge.getApexLicenses({}),
  ]) {
    await assert.rejects(
      call,
      (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnavailableKiteBinary
    );
  }
});

test('KiteBridge StaticFallbackTransport validates configs before reporting UnavailableKiteBinary', async () => {
  const bridge = new KiteBridge();

  await assert.rejects(
    () =>
      bridge.runDockingJob({
        complex_id: '2HYY',
        execution: { profile: ExecutionProfile.BuiltinApex },
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidDockingConfig
  );

  await assert.rejects(
    () =>
      bridge.runDockingJob({
        complex_id: '2HYY',
        profile: KiteProfile.Custom,
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidDockingConfig
  );

  await assert.rejects(
    () =>
      bridge.runDockingJob({
        complex_id: '2HYY',
        num_modes: 501,
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidDockingConfig
  );

  await assert.rejects(
    () =>
      bridge.runDockingJob({
        complex_id: '2HYY',
        grid_box: { center: [0, 0, 0], size: [0, 20, 20], padding_angstrom: 4 },
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidGridBox
  );

  await assert.rejects(
    () =>
      bridge.runDockingJob({
        complex_id: '2HYY',
        runtime: { compute_device: ComputeDevice.Gpu },
        execution: { profile: ExecutionProfile.ExternalBinary, kite_bin_path: 'C:\\kite\\kite.exe' },
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnavailableKiteBinary
  );
});

test('normalizeBatchDockingSpec and validateBatchDockingSpecClient enforce ligand_ids', () => {
  const norm = normalizeBatchDockingSpec({
    complexId: '2HYY',
    ligandIds: ['lig_a', ' lig_b ', 'lig_a', ''],
    profile: KiteProfile.Hop,
  });
  assert.equal(norm.complex_id, '2HYY');
  assert.equal(norm.profile, KiteProfile.Hop);
  assert.deepEqual(norm.ligand_ids, ['lig_a', 'lig_b']);

  assert.throws(
    () =>
      validateBatchDockingSpecClient(
        normalizeBatchDockingSpec({ complex_id: '2HYY', ligand_ids: [] })
      ),
    (err) =>
      err instanceof KiteStudioError &&
      err.code === KiteErrorCode.EmptyLigandLibrary &&
      err.field === 'ligand_ids'
  );
});

test('StaticFallbackTransport supports mmCIF receptor upload, multi-record SDF/MOL2 library, batch docking, cancellation, and CSV/XLSX export', async () => {
  const bridge = new KiteBridge();

  const cifContent = [
    'data_TEST_APO',
    'loop_',
    '_atom_site.group_PDB',
    '_atom_site.id',
    '_atom_site.type_symbol',
    '_atom_site.label_atom_id',
    '_atom_site.label_comp_id',
    '_atom_site.label_asym_id',
    '_atom_site.label_seq_id',
    '_atom_site.Cartn_x',
    '_atom_site.Cartn_y',
    '_atom_site.Cartn_z',
    'ATOM 1 N N ALA A 1 10.000 20.000 30.000',
    'ATOM 2 C CA ALA A 1 11.200 20.500 30.200',
    'ATOM 3 O O ASP A 2 12.100 21.000 31.100',
    '#',
  ].join('\n');

  const upRec = await bridge.uploadReceptor({
    filename: 'apo_target.cif',
    content: cifContent,
  });
  assert.equal(upRec.format, ReceptorFormat.Mmcif);
  assert.equal(upRec.is_user_uploaded, true);
  assert.equal(upRec.summary.protein_atom_count, 3);
  assert.equal(upRec.summary.ligand_atom_count, 0);

  const complexes = await bridge.listComplexes();
  assert.ok(complexes.some((c) => c.id === upRec.summary.id));
  const loaded = await bridge.loadComplexPdb(upRec.summary.id);
  assert.ok(loaded.pdbText.includes('ATOM'));

  const multiSdf = [
    'Aspirin',
    '  KITE-TEST',
    '',
    '  3  2  0  0  0  0  0  0  0  0999 V2000',
    '    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0',
    '    1.4000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0',
    '    2.1000    1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0',
    '  1  2  1  0  0  0  0',
    '  2  3  2  0  0  0  0',
    'M  END',
    '> <SERIES>',
    'test-v2000',
    '',
    '$$$$',
    'V3000Lig',
    '  KITE-TEST',
    '',
    '  0  0  0     0  0            999 V3000',
    'M  V30 BEGIN CTAB',
    'M  V30 COUNTS 3 2 0 0 0',
    'M  V30 BEGIN ATOM',
    'M  V30 1 N 0.0 0.0 0.0 0',
    'M  V30 2 C 1.4 0.0 0.0 0',
    'M  V30 3 O 2.2 1.0 0.0 0',
    'M  V30 END ATOM',
    'M  V30 BEGIN BOND',
    'M  V30 1 1 1 2',
    'M  V30 2 1 2 3',
    'M  V30 END BOND',
    'M  V30 END CTAB',
    'M  END',
    '$$$$',
  ].join('\n');

  const sdfRes = await bridge.uploadLigands({
    filename: 'hits.sdf',
    content: multiSdf,
  });
  assert.equal(sdfRes.added.length, 2);
  assert.equal(sdfRes.added[0].format, LigandFormat.Sdf);
  assert.equal(sdfRes.added[1].name, 'V3000Lig');

  const mol2Content = [
    '@<TRIPOS>MOLECULE',
    'EthanolMol2',
    ' 3 2 0 0 0',
    'SMALL',
    'GASTEIGER',
    '@<TRIPOS>ATOM',
    ' 1 C1 0.0 0.0 0.0 C.3 1 LIG 0.0',
    ' 2 C2 1.5 0.0 0.0 C.3 1 LIG 0.0',
    ' 3 O1 2.2 1.2 0.0 O.3 1 LIG 0.0',
    '@<TRIPOS>BOND',
    ' 1 1 2 1',
    ' 2 2 3 1',
  ].join('\n');

  const mol2Res = await bridge.uploadLigands({
    filename: 'extra.mol2',
    content: mol2Content,
  });
  assert.equal(mol2Res.added.length, 1);
  assert.equal(mol2Res.added[0].format, LigandFormat.Mol2);

  let lib = await bridge.listLigands();
  assert.equal(lib.length, 3);

  await assert.rejects(
    () =>
      bridge.runBatchDocking({
        complex_id: upRec.summary.id,
        ligand_ids: ['missing_lig_id'],
        grid_box: { center: [11, 20.5, 30.5], size: [16, 16, 16], padding_angstrom: 4 },
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.LigandNotFound
  );

  await assert.rejects(
    () =>
      bridge.runBatchDocking({
        complex_id: upRec.summary.id,
        ligand_ids: lib.map((l) => l.ligand_id),
        grid_box: { center: [11, 20.5, 30.5], size: [16, 16, 16], padding_angstrom: 4 },
        num_modes: 3,
        parallel_jobs: 2,
        seed: 42,
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnavailableKiteBinary
  );

  // Export CSV & XLSX using stored batch report schema (including 3 CNN columns)
  bridge.transport._batchReports.set('batch_test_1', {
    batch_id: 'batch_test_1',
    complex_id: upRec.summary.id,
    status: BatchJobStatus.Completed,
    results: [
      {
        rank: 1,
        ligand_id: lib[0].ligand_id,
        ligand_name: lib[0].name,
        source_file: lib[0].source_file,
        format: lib[0].format,
        status: 'completed',
        heavy_atom_count: lib[0].heavy_atom_count,
        rotatable_bonds: lib[0].rotatable_bonds,
        molecular_weight: lib[0].molecular_weight,
        best_affinity_kcal: -8.9,
        best_cnn_score: 0.8421,
        best_cnn_affinity_pk: 6.75,
        best_native_score: -28.4,
        best_ligand_efficiency: 0.35,
        best_hbond_count: 2,
        best_source_engine: 'KITE3',
        pose_count: 3,
        elapsed_ms: 42,
      },
    ],
  });

  const csvOut = await bridge.exportBatchResults('batch_test_1', BatchExportFormat.Csv);
  assert.ok(csvOut.filename.endsWith('.csv'));
  assert.ok(csvOut.bytes instanceof Uint8Array);
  const csvText = new TextDecoder().decode(csvOut.bytes);
  assert.ok(csvText.startsWith('Rank,Ligand ID,Ligand Name'));
  assert.ok(csvText.includes('Best CNN Score,Best CNN pK,Best Native Score'));
  assert.ok(csvText.includes('Aspirin'));

  const xlsxOut = await bridge.exportBatchResults('batch_test_1', BatchExportFormat.Xlsx);
  assert.ok(xlsxOut.filename.endsWith('.xlsx'));
  assert.ok(xlsxOut.bytes instanceof Uint8Array);
  assert.deepEqual(Array.from(xlsxOut.bytes.slice(0, 4)), [0x50, 0x4b, 0x03, 0x04]);

  assert.equal(await bridge.cancelBatchDocking('batch_test_1'), false);

  // Remove & clear
  const removed = await bridge.removeLigand(lib[0].ligand_id);
  assert.equal(removed, true);
  assert.equal((await bridge.listLigands()).length, 2);
  const cleared = await bridge.clearLigands();
  assert.equal(cleared, 2);
  assert.equal((await bridge.listLigands()).length, 0);
});

test('normalizeMeasureGeometryRequest and validateMeasureGeometryRequestClient enforce schema & InvalidMeasurement', () => {
  const norm = normalizeMeasureGeometryRequest({
    complexId: '2HYY',
    kind: 'ANGLE',
    atoms: [
      { source: 'RECEPTOR', chain: 'A', resSeq: 381, atomName: 'OD1', resName: 'ASP' },
      { source: 'ligand', chain: 'A', resSeq: 600, atomName: 'O29', atomIndex: 15 },
      { source: 'receptor', chain: 'A', resSeq: 381, atomName: 'OD2', coordsOverride: [1, 2, 3] },
    ],
    ligandId: 'lig_1',
    centeredLigandCoords: new Float32Array([0.1, 0.2, 0.3]),
  });

  assert.equal(norm.complex_id, '2HYY');
  assert.equal(norm.kind, MeasurementKind.Angle);
  assert.equal(norm.atoms.length, 3);
  assert.equal(norm.atoms[0].source, AtomSourceKind.Receptor);
  assert.equal(norm.atoms[1].atom_index, 15);
  assert.deepEqual(norm.atoms[2].coords_override, [1, 2, 3]);
  assert.equal(norm.ligand_id, 'lig_1');
  assert.equal(norm.centered_ligand_coords.length, 3);
  assert.ok(Math.abs(norm.centered_ligand_coords[0] - 0.1) < 1e-6);

  assert.equal(validateMeasureGeometryRequestClient(norm), norm);

  const crystNorm = normalizeMeasureGeometryRequest({
    complexId: '2HYY',
    kind: MeasurementKind.Distance,
    atoms: [
      { source: 'crystal-ligand', chain: 'A', resSeq: 600, atomName: 'O29', resName: 'STI', coords: [2, 3, 4] },
      { source: 'ligand', chain: 'A', resSeq: 600, atomName: 'O29', resName: 'STI', coordsOverride: [5, 3, 4] },
    ],
  });
  assert.equal(crystNorm.atoms[0].source, AtomSourceKind.Ligand);
  assert.equal(crystNorm.atoms[0].res_name, 'STI(Cryst)');
  assert.deepEqual(crystNorm.atoms[0].coords_override, [2, 3, 4]);
  assert.equal(validateMeasureGeometryRequestClient(crystNorm), crystNorm);

  assert.throws(
    () =>
      validateMeasureGeometryRequestClient(
        normalizeMeasureGeometryRequest({
          complex_id: '2HYY',
          kind: MeasurementKind.Distance,
          atoms: [{ source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'CA' }],
        })
      ),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidMeasurement
  );

  assert.throws(
    () =>
      validateMeasureGeometryRequestClient(
        normalizeMeasureGeometryRequest({
          complex_id: '2HYY',
          kind: MeasurementKind.Angle,
          atoms: [
            { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'N' },
            { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'CA' },
          ],
        })
      ),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidMeasurement
  );

  assert.throws(
    () =>
      validateMeasureGeometryRequestClient(
        normalizeMeasureGeometryRequest({
          complex_id: '2HYY',
          kind: 'dihedral',
          atoms: [
            { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'N' },
            { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'CA' },
          ],
        })
      ),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidMeasurement
  );

  assert.throws(
    () =>
      validateMeasureGeometryRequestClient(
        normalizeMeasureGeometryRequest({
          complex_id: '2HYY',
          kind: MeasurementKind.Distance,
          atoms: [
            { source: 'unknown_src', chain: 'A', res_seq: 1, atom_name: 'N' },
            { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'CA' },
          ],
        })
      ),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidMeasurement
  );

  assert.throws(
    () =>
      validateMeasureGeometryRequestClient(
        normalizeMeasureGeometryRequest({
          complex_id: '2HYY',
          kind: MeasurementKind.Distance,
          atoms: [
            { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'N', coords_override: [1, NaN, 3] },
            { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'CA' },
          ],
        })
      ),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidMeasurement
  );

  assert.throws(
    () =>
      validateMeasureGeometryRequestClient(
        normalizeMeasureGeometryRequest({
          complex_id: 'bad id!',
          kind: MeasurementKind.Distance,
          atoms: [
            { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'N' },
            { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'CA' },
          ],
        })
      ),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidComplexId
  );
});

test('StaticFallbackTransport.getComplexSequence and measureGeometry support 2HYY, uploaded mmCIF, exact 90.0 deg angle, and degenerate rejection', async () => {
  const bridge = new KiteBridge();

  const seq2hyy = await bridge.getComplexSequence('2HYY');
  assert.equal(seq2hyy.complex_id, '2HYY');
  assert.equal(seq2hyy.chains.length, 1);
  assert.equal(seq2hyy.total_residues, 263);
  assert.ok(seq2hyy.pocket_residue_count > 0);

  const chainA = seq2hyy.chains.find((c) => c.chain_id === 'A');
  assert.ok(chainA);
  assert.equal(chainA.residue_count, 263);
  assert.equal(chainA.residues[0].res_name, 'TRP');
  assert.equal(chainA.residues[0].code1, 'W');
  assert.equal(chainA.residues[0].ca_coords.length, 3);

  const met318 = chainA.residues.find((r) => r.res_seq === 318);
  assert.ok(met318);
  assert.equal(met318.res_name, 'MET');
  assert.equal(met318.code1, 'M');
  assert.equal(met318.is_pocket, true);

  const helix249 = chainA.residues.find((r) => r.res_seq === 249);
  assert.equal(helix249?.ss, SecondaryStructureKind.Helix);
  const sheet242 = chainA.residues.find((r) => r.res_seq === 242);
  assert.equal(sheet242?.ss, SecondaryStructureKind.Sheet);

  assert.ok(seq2hyy.selectable_atoms.some((a) => a.source === AtomSourceKind.Receptor));
  assert.ok(seq2hyy.selectable_atoms.some((a) => a.source === AtomSourceKind.Ligand));

  // Uploaded mmCIF sequence extraction + centered ligand pocket detection
  const cifContent = [
    'data_TEST_CIF_SEQ',
    'loop_',
    '_atom_site.group_PDB',
    '_atom_site.id',
    '_atom_site.type_symbol',
    '_atom_site.label_atom_id',
    '_atom_site.label_comp_id',
    '_atom_site.label_asym_id',
    '_atom_site.label_seq_id',
    '_atom_site.Cartn_x',
    '_atom_site.Cartn_y',
    '_atom_site.Cartn_z',
    'ATOM 1 N N ALA A 1 10.000 20.000 30.000',
    'ATOM 2 C CA ALA A 1 11.200 20.500 30.200',
    'ATOM 3 O O ASP A 2 12.100 21.000 31.100',
    '#',
  ].join('\n');
  const upCif = await bridge.uploadReceptor({ filename: 'seq_target.cif', content: cifContent });
  const seqCif = await bridge.getComplexSequence(upCif.summary.id);
  assert.equal(seqCif.complex_id, upCif.summary.id);
  assert.equal(seqCif.chains.length, 1);
  assert.equal(seqCif.total_residues, 2);
  assert.equal(seqCif.pocket_residue_count, 0);
  assert.equal(seqCif.chains[0].residues[0].code1, 'A');
  assert.deepEqual(seqCif.chains[0].residues[0].ca_coords, [11.2, 20.5, 30.2]);
  assert.equal(seqCif.chains[0].residues[1].code1, 'D');
  assert.equal(seqCif.chains[0].residues[1].ca_coords, null);
  assert.equal(seqCif.selectable_atoms.length, 3);

  const sdfRes = await bridge.uploadLigands({
    filename: 'probe.sdf',
    content: [
      'ProbeLig',
      '  KITE-TEST',
      '',
      '  1  0  0  0  0  0  0  0  0  0999 V2000',
      '    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0',
      'M  END',
      '$$$$',
    ].join('\n'),
  });
  const ligId = sdfRes.added[0].ligand_id;
  const seqWithDockedLig = await bridge.getComplexSequence(upCif.summary.id, {
    ligandId: ligId,
    centeredCoords: [11.5, 20.5, 30.2],
  });
  assert.equal(seqWithDockedLig.pocket_residue_count, 2);
  assert.ok(seqWithDockedLig.selectable_atoms.some((a) => a.source === AtomSourceKind.Ligand));

  // Exact Distance between 2HYY MET A:318.N and MET A:318.CA
  const distRes = await bridge.measureGeometry({
    complex_id: '2HYY',
    kind: MeasurementKind.Distance,
    atoms: [
      { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 318, atom_name: 'N' },
      { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 318, atom_name: 'CA' },
    ],
  });
  assert.equal(distRes.kind, MeasurementKind.Distance);
  assert.equal(distRes.unit, 'Å');
  assert.equal(distRes.atoms.length, 2);
  const expectedDist = Math.hypot(20.028 - 19.652, 10.404 - 9.668, 9.18 - 10.399);
  assert.ok(Math.abs(distRes.value - expectedDist) < 0.002);
  assert.equal(distRes.label, `${expectedDist.toFixed(2)} Å`);

  // Receptor-to-ligand distance in 2HYY
  const recLigDist = await bridge.measureGeometry({
    complex_id: '2HYY',
    kind: MeasurementKind.Distance,
    atoms: [
      { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 318, atom_name: 'N' },
      { source: AtomSourceKind.Ligand, chain: 'A', res_seq: 600, atom_name: 'C1' },
    ],
  });
  assert.equal(recLigDist.kind, MeasurementKind.Distance);
  assert.ok(recLigDist.value > 1.5 && recLigDist.value < 10.0);

  // Exact 90.0 deg Angle via coords_override
  const angleRes = await bridge.measureGeometry({
    complex_id: '2HYY',
    kind: MeasurementKind.Angle,
    atoms: [
      { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 318, atom_name: 'N', coords_override: [1, 0, 0] },
      { source: AtomSourceKind.Ligand, chain: 'A', res_seq: 600, atom_name: 'C1', coords_override: [0, 0, 0] },
      { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 318, atom_name: 'CA', coords_override: [0, 1, 0] },
    ],
  });
  assert.equal(angleRes.kind, MeasurementKind.Angle);
  assert.equal(angleRes.value, 90.0);
  assert.equal(angleRes.unit, '°');
  assert.equal(angleRes.label, '90.0°');
  assert.equal(angleRes.atoms.length, 3);

  // Degenerate zero-length vector rejection for both Angle and Distance
  await assert.rejects(
    () =>
      bridge.measureGeometry({
        complex_id: '2HYY',
        kind: MeasurementKind.Angle,
        atoms: [
          { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 318, atom_name: 'N', coords_override: [0, 0, 0] },
          { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 318, atom_name: 'CA', coords_override: [0, 0, 0] },
          { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 318, atom_name: 'C', coords_override: [1, 0, 0] },
        ],
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidMeasurement
  );

  await assert.rejects(
    () =>
      bridge.measureGeometry({
        complex_id: '2HYY',
        kind: MeasurementKind.Distance,
        atoms: [
          { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'N', coords_override: [2, 3, 4] },
          { source: AtomSourceKind.Receptor, chain: 'A', res_seq: 1, atom_name: 'N', coords_override: [2, 3, 4] },
        ],
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidMeasurement
  );
});

test('normalizeSuperposeRequest, validateSuperposeRequestClient, and StaticFallbackTransport.superposeComplexes', async () => {
  assert.equal(SuperposeMode.CaSequence, 'ca_sequence');
  assert.equal(SuperposeMode.Backbone, 'backbone');
  assert.equal(SuperposeMode.Pocket5A, 'pocket_5a');
  assert.equal(KiteErrorCode.InvalidSuperpose, 'INVALID_SUPERPOSE');

  const norm = normalizeSuperposeRequest({
    referenceId: '3HTB',
    mobileId: '2HYY',
    referenceChain: '  ',
    mobileChain: 'A',
    mode: 'pocket_5a',
    pruneCutoffAngstrom: 2.5,
  });
  assert.equal(norm.reference_id, '3HTB');
  assert.equal(norm.mobile_id, '2HYY');
  assert.equal(norm.reference_chain, null);
  assert.equal(norm.mobile_chain, 'A');
  assert.equal(norm.mode, SuperposeMode.Pocket5A);
  assert.equal(norm.iterative_prune, true);
  assert.equal(norm.prune_cutoff_angstrom, 2.5);
  assert.equal(validateSuperposeRequestClient(norm), norm);

  assert.throws(
    () => validateSuperposeRequestClient({ ...norm, mode: 'unknown_mode' }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidSuperpose
  );
  assert.throws(
    () => validateSuperposeRequestClient({ ...norm, prune_cutoff_angstrom: 0.2 }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidSuperpose
  );
  assert.throws(
    () => validateSuperposeRequestClient({ ...norm, mobile_id: '../bad' }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidComplexId
  );

  const bridge = new KiteBridge();
  assert.equal(await bridge.saveExportedFile({ filename: 'test.svg', bytes: '<svg/>' }), null);
  assert.equal(await bridge.computeMolecularSurface({ complex_id: '2HYY' }), null);
  await assert.rejects(
    () => bridge.superposeComplexes({ reference_id: '3HTB', mobile_id: '2HYY' }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InternalError
  );

  const surfReq = normalizeMolecularSurfaceRequest({
    complexId: '2HYY',
    mode: 'invalid_mode',
    probeRadius: 9.0,
    resolution: 0.1,
    centeredLigandCoords: [1, 2, 3, 4, 5, 6],
    carveMode: 'preset',
    smoothPasses: 15,
    exclude_residues: [' A:318 ', 'A:381', 'A:318'],
  });
  assert.equal(surfReq.complex_id, '2HYY');
  assert.equal(surfReq.mode, 'ses');
  assert.equal(surfReq.probe_radius, 3.0);
  assert.equal(surfReq.resolution, 0.20);
  assert.equal(surfReq.carve_mode, 'preset');
  assert.equal(surfReq.smooth_passes, 10);
  assert.deepEqual(surfReq.exclude_residues, ['A:318', 'A:381']);
  assert.deepEqual(surfReq.centered_ligand_coords, [
    [1, 2, 3],
    [4, 5, 6],
  ]);

  // MD wire constants & StaticFallbackTransport contracts
  assert.equal(MdFormat.Xtc, 'xtc');
  assert.equal(MdFormat.Dcd, 'dcd');
  assert.equal(MdAlignMode.Ca, 'ca');
  assert.equal(MdExportKind.TimeSeries, 'time_series');
  assert.equal(KiteErrorCode.MdSessionNotFound, 'MD_SESSION_NOT_FOUND');
  assert.equal(KiteErrorCode.InvalidMdInput, 'INVALID_MD_INPUT');

  const mdReq = normalizeMdAnalyzeRequest({
    sessionId: 'md_1',
    alignMode: 'BACKBONE',
    referenceFrame: -3,
    stride: 0,
    startFrame: 2,
    endFrame: 1,
    computeSasa: false,
    sasaMaxSamples: 9999,
    hbondCutoffAngstrom: 10.0,
    metalCutoffAngstrom: 0.2,
  });
  assert.equal(mdReq.session_id, 'md_1');
  assert.equal(mdReq.align_mode, MdAlignMode.Backbone);
  assert.equal(mdReq.reference_frame, 0);
  assert.equal(mdReq.stride, 1);
  assert.equal(mdReq.start_frame, 2);
  assert.equal(mdReq.end_frame, 3);
  assert.equal(mdReq.compute_sasa, false);
  assert.equal(mdReq.sasa_max_samples, 500);
  assert.equal(mdReq.hbond_cutoff_angstrom, 6.0);
  assert.equal(mdReq.metal_cutoff_angstrom, 1.8);

  assert.equal(await bridge.pickMdFile('topology'), null);
  assert.deepEqual(await bridge.listMdSessions(), []);
  await assert.rejects(
    () => bridge.openMdSession({ topology_path: 'foo.gro' }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidMdInput
  );
});

test('AutoDock Vina v1.2.7 pipeline, vinaBinPath normalization, Vinardo scoring, and exhaustiveness bounds', () => {
  assert.equal(ApexPipeline.AutoDockVina, 'vina');
  assert.equal(ScoringFunction.Vinardo, 'vinardo');

  const snake = normalizeDockingSpec({
    complex_id: '2HYY',
    pipeline: 'VINA',
    exhaustiveness: 16,
    scoring: { scoring_function: 'vinardo' },
    execution: { vina_bin_path: '  C:\\tools\\vina.exe  ' },
  });
  assert.equal(snake.pipeline, ApexPipeline.AutoDockVina);
  assert.equal(snake.exhaustiveness, 16);
  assert.equal(snake.scoring.scoring_function, ScoringFunction.Vinardo);
  assert.equal(snake.execution.vina_bin_path, 'C:\\tools\\vina.exe');
  assert.doesNotThrow(() => validateDockingSpecClient(snake));

  const camel = normalizeDockingSpec({
    complexId: '3HTB',
    pipeline: 'vina',
    vinaBinPath: '/usr/local/bin/vina',
  });
  assert.equal(camel.execution.vina_bin_path, '/usr/local/bin/vina');
  assert.doesNotThrow(() => validateDockingSpecClient(camel));

  for (const badExh of [0, -1, 65, 8.5]) {
    const bad = normalizeDockingSpec({
      complex_id: '2HYY',
      pipeline: 'vina',
      exhaustiveness: badExh,
    });
    assert.throws(
      () => validateDockingSpecClient(bad),
      (err) =>
        err instanceof KiteStudioError &&
        err.code === KiteErrorCode.InvalidDockingConfig &&
        err.field === 'exhaustiveness'
    );
  }
});

test('ApexPlus preset, AffinityConfig normalization, LocalA3m .a3m validation, and idempotency_key', () => {
  assert.equal(KiteProfile.ApexPlus, 'apex_plus');
  assert.equal(AffinityMode.Hybrid, 'hybrid');
  assert.equal(AffinityMode.Standard, 'standard');
  assert.equal(AffinityMsaMode.QueryOnly, 'query_only');
  assert.equal(AffinityMsaMode.LocalA3m, 'local_a3m');
  assert.equal(AffinityMsaMode.AutoMmseqs2, 'auto_mmseqs2');
  assert.equal(ApexBinaryTier.ApexPlusAffinity, 'apex_plus_affinity');
  assert.equal(BatchExportFormat.AffinityCsv, 'affinity_csv');
  assert.equal(AtomSourceKind.CrystalLigand, 'crystal_ligand');

  assert.deepEqual(PROFILE_ENGINE_PRESETS[KiteProfile.ApexPlus], {
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: true,
    kite_ga_chemplp: true,
  });

  const apexPlus = normalizeDockingSpec({
    complex_id: '2HYY',
    profile: 'apex+',
  });
  assert.equal(apexPlus.profile, KiteProfile.ApexPlus);
  assert.equal(apexPlus.affinity.enabled, true);
  assert.equal(apexPlus.affinity.mode, AffinityMode.Hybrid);
  assert.equal(apexPlus.affinity.msa_mode, AffinityMsaMode.QueryOnly);
  assert.doesNotThrow(() => validateDockingSpecClient(apexPlus));

  const badExt = normalizeDockingSpec({
    complex_id: '2HYY',
    profile: KiteProfile.ApexPlus,
    affinity: {
      enabled: true,
      msa_mode: AffinityMsaMode.LocalA3m,
      msa_paths: ['A:/tmp/not_alignment.fasta'],
    },
  });
  assert.throws(
    () => validateDockingSpecClient(badExt),
    (err) =>
      err instanceof KiteStudioError &&
      err.code === KiteErrorCode.InvalidDockingConfig &&
      err.field === 'affinity.msa_paths'
  );

  const okA3m = normalizeDockingSpec({
    complex_id: '2HYY',
    profile: KiteProfile.ApexPlus,
    affinity: {
      enabled: true,
      msa_mode: AffinityMsaMode.LocalA3m,
      msa_paths: ['A:C:\\msa\\chain_a.a3m.gz'],
    },
  });
  assert.doesNotThrow(() => validateDockingSpecClient(okA3m));

  const batchWithKey = normalizeBatchDockingSpec({
    complex_id: '2HYY',
    ligand_ids: ['lig_1'],
    idempotencyKey: 'batch-idem-001',
  });
  assert.equal(batchWithKey.idempotency_key, 'batch-idem-001');
});

test('StaticFallbackTransport supports AffinityCsv (33 cols), 3-sheet XLSX, CrystalLigand sequence source, and comparePoses', async () => {
  const bridge = new KiteBridge({ forceStaticFallback: true });
  const caps = await bridge.getDockingCapabilities();
  assert.equal(caps.supports_apex_plus, false);
  assert.equal(caps.supports_boltz2_affinity, false);
  assert.equal(caps.supports_universal_rescore, false);

  const seq = await bridge.getComplexSequence('2HYY');
  assert.ok(seq.selectable_atoms.some((a) => a.source === AtomSourceKind.CrystalLigand));

  bridge.transport._batchReports.set('batch_aff_1', {
    batch_id: 'batch_aff_1',
    complex_id: '2HYY',
    status: BatchJobStatus.Completed,
    boltz2_affinity_enabled: true,
    boltz2_rescored_count: 1,
    boltz2_msa_source: 'query_only',
    results: [
      {
        rank: 1,
        ligand_id: 'lig_sti',
        ligand_name: 'Imatinib',
        source_file: 'sti.sdf',
        format: LigandFormat.Sdf,
        status: 'completed',
        heavy_atom_count: 37,
        rotatable_bonds: 7,
        molecular_weight: 493.60,
        best_affinity_kcal: -11.4,
        best_cnn_score: 0.9123,
        best_cnn_affinity_pk: 8.45,
        best_native_score: -33.2,
        best_ligand_efficiency: 0.308,
        best_hbond_count: 4,
        best_source_engine: 'kite2',
        pose_count: 10,
        elapsed_ms: 820,
        boltz2_affinity_rank: 1,
        boltz2_hybrid_s_rank: 0.9621,
        boltz2_hybrid_pk: 8.812,
        boltz2_best_s_rank: 0.9412,
        boltz2_best_p_bind: 0.985,
        boltz2_msa_source: 'query_only',
        poses: [
          {
            pose_id: 1,
            boltz2_affinity: {
              affinity_rank: 1,
              y_hat_log10_um: -2.812,
            },
          },
        ],
      },
    ],
  });

  const affCsv = await bridge.exportBatchResults('batch_aff_1', BatchExportFormat.AffinityCsv);
  assert.equal(affCsv.filename, 'batch_aff_1_affinity_screening.csv');
  const lines = new TextDecoder().decode(affCsv.bytes).trim().split(/\r?\n/);
  assert.equal(lines[0].split(',').length, 33);
  assert.ok(lines[0].endsWith('boltz2_best_y_hat_log10_um,boltz2_msa_source'));
  assert.equal(lines[1].split(',').length, 33);

  const xlsx3 = await bridge.exportBatchResults('batch_aff_1', BatchExportFormat.Xlsx);
  const xlsxAscii = new TextDecoder('latin1').decode(xlsx3.bytes);
  assert.ok(xlsxAscii.includes('Boltz-2 GPU Affinity'));
  assert.ok(xlsxAscii.includes('xl/worksheets/sheet3.xml'));

  await assert.rejects(
    () => bridge.runApexRescore({ complex_id: '2HYY' }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnavailableKiteBinary
  );

  const data2hyy = await bridge.transport._ensureComplexData('2HYY');
  const cx2hyy = [];
  for (const a of data2hyy.parsed.ligandAtoms) {
    cx2hyy.push(
      a.x - data2hyy.parsed.centroid[0],
      a.y - data2hyy.parsed.centroid[1],
      a.z - data2hyy.parsed.centroid[2]
    );
  }
  const cmp = await bridge.comparePoses({
    complex_id: '2HYY',
    candidates: [
      { label: 'Crystal Reference', role: 'crystal_reference', is_crystal: true },
      { label: 'Centered Copy', role: 'pose', centered_coords: cx2hyy },
    ],
  });
  assert.equal(cmp.cutoff_schema, 'kite-ifp-v2');
  assert.equal(cmp.candidates.length, 2);
  assert.equal(cmp.pairwise.length, 4);
  assert.equal(cmp.pairwise[1].sym_rmsd_angstrom, null);
  assert.equal(cmp.pairwise[1].raw_rmsd_angstrom, 0);
  assert.equal(cmp.pairwise[1].ifp_tanimoto, 1);
  assert.ok(cmp.residue_matrix.length > 0);

  await assert.rejects(
    () =>
      bridge.comparePoses({
        complex_id: '2HYY',
        candidates: [
          { label: 'Crystal Reference', role: 'crystal_reference', is_crystal: true },
          { label: 'Unresolved', pose_id: 999999 },
        ],
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidDockingConfig
  );
});

test('Faz 4.1 bridge project enums, StaticFallbackTransport audit, and WsTransport framing', async () => {
  assert.equal(KiteErrorCode.InvalidProjectArchive, 'INVALID_PROJECT_ARCHIVE');
  assert.equal(KiteErrorCode.ProjectIntegrityFailed, 'PROJECT_INTEGRITY_FAILED');
  assert.equal(KiteErrorCode.ApprovalRequired, 'APPROVAL_REQUIRED');
  assert.equal(KiteErrorCode.ApprovalDenied, 'APPROVAL_DENIED');
  assert.equal(KiteErrorCode.ApprovalExpired, 'APPROVAL_EXPIRED');
  assert.equal(KiteErrorCode.PolicyDenied, 'POLICY_DENIED');
  assert.deepEqual(Object.values(MdTrajectoryPolicy), [
    'auto_threshold',
    'always_embed',
    'external_ref_only',
  ]);
  assert.deepEqual(Object.values(ReproducibilityGrade), [
    'exact_deterministic',
    'gpu_stochastic_seeded',
    'external_unpinned',
  ]);

  const staticBridge = new KiteBridge();
  const audit = await staticBridge.getProjectAudit();
  assert.equal(audit.active_project, null);
  assert.equal(audit.integrity, null);
  assert.deepEqual(audit.run_manifests, []);
  await assert.rejects(
    () => staticBridge.saveProject({ title: 'Blocked' }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnsupportedFormat
  );
  await assert.rejects(
    () => staticBridge.loadProject(new Uint8Array([1, 2, 3, 4])),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnsupportedFormat
  );
});

test('Tab 5 Affinity enums, normalizeAffinityConfig, validateDockingSpecClient, and StaticFallbackTransport guards', async () => {
  assert.deepEqual(Object.values(ExternalDockerDriver), [
    'vina',
    'qvina2',
    'smina',
    'gnina',
    'kite',
    'custom_template',
  ]);
  assert.deepEqual(Object.values(ExperimentalActivityUnit), [
    'pk',
    'ki_nm',
    'kd_nm',
    'ic50_nm',
    'ki_um',
    'kd_um',
    'ic50_um',
    'delta_g_kcal_mol',
  ]);

  const normSnake = normalizeAffinityConfig({
    enabled: true,
    top_n_ligands: 25,
    weights_path: 'C:\\weights\\bf16.kaff2',
    affinity_seed: 1337,
    msa_cache_dir: 'C:\\msa_cache',
    max_msa_seqs: 128,
    ligand_resname: 'STI',
  });
  assert.equal(normSnake.enabled, true);
  assert.equal(normSnake.top_n_ligands, 25);
  assert.equal(normSnake.weights_path, 'C:\\weights\\bf16.kaff2');
  assert.equal(normSnake.affinity_seed, 1337);
  assert.equal(normSnake.msa_cache_dir, 'C:\\msa_cache');
  assert.equal(normSnake.max_msa_seqs, 128);
  assert.equal(normSnake.ligand_resname, 'STI');

  const normCamel = normalizeAffinityConfig({
    enabled: true,
    topNLigands: 12,
    weightsPath: 'D:\\custom.kaff',
    affinitySeed: 99,
    msaCacheDir: 'D:\\cache',
    maxMsaSeqs: 64,
    ligandResname: 'LIG1',
  });
  assert.equal(normCamel.top_n_ligands, 12);
  assert.equal(normCamel.weights_path, 'D:\\custom.kaff');
  assert.equal(normCamel.affinity_seed, 99);
  assert.equal(normCamel.msa_cache_dir, 'D:\\cache');
  assert.equal(normCamel.max_msa_seqs, 64);
  assert.equal(normCamel.ligand_resname, 'LIG1');

  const validSpec = normalizeDockingSpec({ complex_id: '2HYY', affinity: normSnake });
  assert.doesNotThrow(() => validateDockingSpecClient(validSpec));

  for (const badTopN of [0, 20000]) {
    const spec = normalizeDockingSpec({
      complex_id: '2HYY',
      affinity: normalizeAffinityConfig({ enabled: true, top_n_ligands: badTopN }),
    });
    assert.throws(
      () => validateDockingSpecClient(spec),
      (err) =>
        err instanceof KiteStudioError &&
        err.code === KiteErrorCode.InvalidDockingConfig &&
        err.field === 'affinity.top_n_ligands'
    );
  }

  for (const badMsa of [0, 20000]) {
    const spec = normalizeDockingSpec({
      complex_id: '2HYY',
      affinity: normalizeAffinityConfig({ enabled: true, max_msa_seqs: badMsa }),
    });
    assert.throws(
      () => validateDockingSpecClient(spec),
      (err) =>
        err instanceof KiteStudioError &&
        err.code === KiteErrorCode.InvalidDockingConfig &&
        err.field === 'affinity.max_msa_seqs'
    );
  }

  const badResSpec = normalizeDockingSpec({
    complex_id: '2HYY',
    affinity: normalizeAffinityConfig({ enabled: true, ligand_resname: 'TOO_LONG!' }),
  });
  assert.throws(
    () => validateDockingSpecClient(badResSpec),
    (err) =>
      err instanceof KiteStudioError &&
      err.code === KiteErrorCode.InvalidDockingConfig &&
      err.field === 'affinity.ligand_resname'
  );

  const staticBridge = new KiteBridge();
  await assert.rejects(
    () => staticBridge.runUniversalScoreBatch({}),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnavailableKiteBinary
  );
  await assert.rejects(
    () => staticBridge.runExternalDockerAffinity({}),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnavailableKiteBinary
  );
  await assert.rejects(
    () => staticBridge.runApexSupport({}),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnavailableKiteBinary
  );
  await assert.rejects(
    () => staticBridge.evaluateAffinityBenchmark({}),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnsupportedFormat
  );
  assert.equal(await staticBridge.pickAffinityPath('kaff_weights'), null);
});

test('normalizeMultiProteinBatchSpec, client validation, and StaticFallbackTransport multi-protein contract', async () => {
  const norm = normalizeMultiProteinBatchSpec({
    targets: [
      { complex_id: '2HYY', box_mode: 'auto', padding_angstrom: 4.0 },
      {
        complex_id: '3HTB',
        box_mode: 'custom',
        grid_box: { center: [10, 20, 30], size: [22, 22, 22], padding_angstrom: 4.0 },
      },
      { complex_id: '2hyy', box_mode: 'blind' }, // duplicate case-insensitive -> deduped
    ],
    ligand_ids: ['lig_1', 'lig_2', 'lig_1'],
    pipeline: ApexPipeline.AutoDockVina,
    seed: 77,
    parallel_jobs: 2,
  });

  assert.equal(norm.targets.length, 2);
  assert.equal(norm.targets[0].complex_id, '2HYY');
  assert.equal(norm.targets[0].box_mode, 'auto');
  assert.equal(norm.targets[1].complex_id, '3HTB');
  assert.deepEqual(norm.targets[1].grid_box.size, [22, 22, 22]);
  assert.deepEqual(norm.ligand_ids, ['lig_1', 'lig_2']);
  assert.equal(norm.parallel_jobs, 2);
  assert.equal(validateMultiProteinBatchSpecClient(norm), norm);

  assert.throws(
    () =>
      validateMultiProteinBatchSpecClient(
        normalizeMultiProteinBatchSpec({ targets: [], ligand_ids: ['lig_1'] })
      ),
    (err) => err instanceof KiteStudioError && err.field === 'targets'
  );
  assert.throws(
    () =>
      validateMultiProteinBatchSpecClient(
        normalizeMultiProteinBatchSpec({
          targets: [{ complex_id: '2HYY', box_mode: 'custom', grid_box: { center: [0, 0, 0], size: [2, 20, 20] } }],
          ligand_ids: ['lig_1'],
        })
      ),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.InvalidGridBox
  );
  assert.throws(
    () =>
      validateMultiProteinBatchSpecClient(
        normalizeMultiProteinBatchSpec({ targets: ['2HYY'], ligand_ids: [] })
      ),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.EmptyLigandLibrary
  );

  // Per-protein custom ligand_ids: accepted even with empty top-level ligand_ids when every target defines its own subset
  const perTargetCustom = validateMultiProteinBatchSpecClient(
    normalizeMultiProteinBatchSpec({
      targets: [
        { complex_id: '2HYY', box_mode: 'auto', ligand_ids: ['lig_1', 'lig_2', 'lig_1'] },
        { complex_id: '3HTB', box_mode: 'blind', ligandIds: ['lig_3'] },
      ],
      ligand_ids: [],
    })
  );
  assert.deepEqual(perTargetCustom.targets[0].ligand_ids, ['lig_1', 'lig_2']);
  assert.deepEqual(perTargetCustom.targets[1].ligand_ids, ['lig_3']);

  assert.throws(
    () =>
      validateMultiProteinBatchSpecClient(
        normalizeMultiProteinBatchSpec({
          targets: [{ complex_id: '2HYY', ligand_ids: ['bad ligand id!'] }],
          ligand_ids: [],
        })
      ),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.LigandNotFound
  );

  const staticBridge = new KiteBridge();
  await staticBridge.uploadLigands({
    filename: 'test.sdf',
    content: [
      'LigOne',
      '  KITE',
      '',
      '  2  1  0  0  0  0  0  0  0  0999 V2000',
      '    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0',
      '    1.5000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0',
      '  1  2  1  0  0  0  0',
      'M  END',
      '$$$$',
      '',
    ].join('\n'),
  });
  const libs = await staticBridge.listLigands();
  assert.equal(libs.length, 1);

  await assert.rejects(
    () =>
      staticBridge.runMultiProteinBatchDocking({
        targets: [{ complex_id: '2HYY', box_mode: 'auto' }, { complex_id: '3HTB', box_mode: 'auto' }],
        ligand_ids: [libs[0].ligand_id],
      }),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.UnavailableKiteBinary
  );
  await assert.rejects(
    () => staticBridge.getMultiProteinReport('matrix_missing'),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.BatchNotFound
  );
  await assert.rejects(
    () => staticBridge.exportMultiProteinResults('matrix_missing', BatchExportFormat.Xlsx),
    (err) => err instanceof KiteStudioError && err.code === KiteErrorCode.BatchNotFound
  );

  // Campaign dry-run resolver via StaticFallbackTransport (group expansion, dedup, apo gate, empty target)
  const campPlan = await staticBridge.resolveCampaign({
    targets: [
      { complex_id: '2HYY', box_mode: 'auto' },
      { complex_id: '3HTB', box_mode: 'auto' },
    ],
    ligand_ids: [],
    campaign: {
      campaign_id: 'camp_bridge_1',
      name: 'Bridge Campaign',
      protein_groups: [{ group_id: 'g_all', name: 'All', complex_ids: ['2HYY', '3HTB'] }],
      ligand_sets: [
        { set_id: 's_1', name: 'Set 1', origin: { kind: 'file', source_file: 'test.sdf' }, ligand_ids: [libs[0].ligand_id] },
        { set_id: 's_unused', name: 'Unused', origin: { kind: 'manual' }, ligand_ids: [libs[0].ligand_id] },
      ],
      assignments: [
        { set_id: 's_1', targets: { kind: 'protein_group', group_id: 'g_all' } },
        { set_id: 's_1', targets: { kind: 'complex_ids', complex_ids: ['2HYY'] } }, // duplicate pair
      ],
      enforce_explicit_apo_box: true,
    },
  });
  assert.equal(campPlan.ready, true);
  assert.equal(campPlan.total_targets, 2);
  assert.equal(campPlan.total_pairs, 2);
  assert.equal(campPlan.duplicate_assignments_removed, 1);
  assert.deepEqual(campPlan.unused_set_ids, ['s_unused']);
});
