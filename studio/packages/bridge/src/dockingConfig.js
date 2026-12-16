export const KiteProfile = Object.freeze({
  Hop: 'hop',
  Cruise: 'cruise',
  Soar: 'soar',
  Apex: 'apex',
  ApexPlus: 'apex_plus',
  Custom: 'custom',
});

export const AffinityMode = Object.freeze({
  Hybrid: 'hybrid',
  Standard: 'standard',
});

export const AffinityMsaMode = Object.freeze({
  QueryOnly: 'query_only',
  LocalA3m: 'local_a3m',
  AutoMmseqs2: 'auto_mmseqs2',
});

export const ExternalDockerDriver = Object.freeze({
  Vina: 'vina',
  Qvina2: 'qvina2',
  Smina: 'smina',
  Gnina: 'gnina',
  Kite: 'kite',
  CustomTemplate: 'custom_template',
});

export const ExperimentalActivityUnit = Object.freeze({
  Pk: 'pk',
  KiNm: 'ki_nm',
  KdNm: 'kd_nm',
  Ic50Nm: 'ic50_nm',
  KiUm: 'ki_um',
  KdUm: 'kd_um',
  Ic50Um: 'ic50_um',
  DeltaGKcalMol: 'delta_g_kcal_mol',
});

export const ApexBinaryTier = Object.freeze({
  ClassicApex: 'classic_apex',
  ApexAffinity: 'apex_affinity',
  ApexPlusAffinity: 'apex_plus_affinity',
  AffinityOnly: 'affinity_only',
});

export const ApexPipeline = Object.freeze({
  Dock: 'dock',
  DockNative: 'dock_native',
  GninaOriginal: 'gnina_original',
  AutoDockVina: 'vina',
});

export const PocketFormat = Object.freeze({
  BoxJson: 'box_json',
  ConfigTxt: 'config_txt',
});

export const ApexScoreMode = Object.freeze({
  Score: 'score',
  ScoreReference: 'score_reference',
});

export const SuperposeMode = Object.freeze({
  CaSequence: 'ca_sequence',
  Backbone: 'backbone',
  Pocket5A: 'pocket_5a',
});

export const MdFormat = Object.freeze({
  Xtc: 'xtc',
  Dcd: 'dcd',
  Pdb: 'pdb',
  Gro: 'gro',
});

export const MdAlignMode = Object.freeze({
  Ca: 'ca',
  Backbone: 'backbone',
  None: 'none',
});

export const MdExportKind = Object.freeze({
  TimeSeries: 'time_series',
  Rmsf: 'rmsf',
  Contacts: 'contacts',
});

export const MdTrajectoryPolicy = Object.freeze({
  AutoThreshold: 'auto_threshold',
  AlwaysEmbed: 'always_embed',
  ExternalRefOnly: 'external_ref_only',
});

export const ReproducibilityGrade = Object.freeze({
  ExactDeterministic: 'exact_deterministic',
  GpuStochasticSeeded: 'gpu_stochastic_seeded',
  ExternalUnpinned: 'external_unpinned',
});

export const ScoringFunction = Object.freeze({
  ApexConsensus: 'apex_consensus',
  VinaEmpirical: 'vina_empirical',
  Vinardo: 'vinardo',
  ChemPlp: 'chem_plp',
  Grid3DInteraction: 'grid3_d_interaction',
});

export const ComputeDevice = Object.freeze({
  Auto: 'auto',
  Cpu: 'cpu',
  Cuda: 'cuda',
  Gpu: 'cuda',
});

export const WaterRetention = Object.freeze({
  StripBulk: 'strip_bulk',
  RetainBridging: 'retain_bridging',
  RetainAll: 'retain_all',
});

export const CofactorRetention = Object.freeze({
  RetainAll: 'retain_all',
  RetainPocketOnly: 'retain_pocket_only',
  StripAll: 'strip_all',
});

export const MetalRetention = Object.freeze({
  RetainAndCoordinate: 'retain_and_coordinate',
  RetainPassive: 'retain_passive',
  StripAll: 'strip_all',
});

export const ProtonationMode = Object.freeze({
  PhysiologicalPh74: 'physiological_ph74',
  CrystalAsIs: 'crystal_as_is',
  AcidicPh55: 'acidic_ph55',
  BasicPh85: 'basic_ph85',
});

export const FlexibleSideChainMode = Object.freeze({
  Rigid: 'rigid',
  PocketPolarAuto: 'pocket_polar_auto',
  ExplicitResidues: 'explicit_residues',
});

export const ExecutionProfile = Object.freeze({
  Auto: 'auto',
  BuiltinApex: 'builtin_apex',
  ExternalBinary: 'external_binary',
});

export const ExternalBinaryProtocol = Object.freeze({
  Auto: 'auto',
  DockJson: 'dock_json',
  KiteCli: 'kite_cli',
});

export const ReceptorFormat = Object.freeze({
  Pdb: 'pdb',
  Mmcif: 'mmcif',
});

export const LigandFormat = Object.freeze({
  Sdf: 'sdf',
  Mol2: 'mol2',
});

export const BatchJobStatus = Object.freeze({
  Queued: 'queued',
  Running: 'running',
  Completed: 'completed',
  Cancelled: 'cancelled',
  Failed: 'failed',
});

export const BatchItemStatus = Object.freeze({
  Pending: 'pending',
  Running: 'running',
  Completed: 'completed',
  Failed: 'failed',
  Skipped: 'skipped',
});

export const BatchExportFormat = Object.freeze({
  Csv: 'csv',
  AffinityCsv: 'affinity_csv',
  Xlsx: 'xlsx',
});

export const SecondaryStructureKind = Object.freeze({
  Helix: 'helix',
  Sheet: 'sheet',
  Coil: 'coil',
});

export const AtomSourceKind = Object.freeze({
  Receptor: 'receptor',
  Ligand: 'ligand',
  CrystalLigand: 'crystal_ligand',
  Metal: 'metal',
});

export const MeasurementKind = Object.freeze({
  Distance: 'distance',
  Angle: 'angle',
});

export const KiteErrorCode = Object.freeze({
  InvalidComplexId: 'INVALID_COMPLEX_ID',
  ComplexNotFound: 'COMPLEX_NOT_FOUND',
  NoLigandAtoms: 'NO_LIGAND_ATOMS',
  InvalidGridBox: 'INVALID_GRID_BOX',
  InvalidDockingConfig: 'INVALID_DOCKING_CONFIG',
  NoSearchEnginesSelected: 'NO_SEARCH_ENGINES_SELECTED',
  UnavailableKiteBinary: 'UNAVAILABLE_KITE_BINARY',
  ExternalBinaryFailed: 'EXTERNAL_BINARY_FAILED',
  UnsupportedComputeDevice: 'UNSUPPORTED_COMPUTE_DEVICE',
  InvalidLigandCoords: 'INVALID_LIGAND_COORDS',
  IoError: 'IO_ERROR',
  ParseError: 'PARSE_ERROR',
  InternalError: 'INTERNAL_ERROR',
  UnsupportedFormat: 'UNSUPPORTED_FORMAT',
  EmptyLigandLibrary: 'EMPTY_LIGAND_LIBRARY',
  LigandNotFound: 'LIGAND_NOT_FOUND',
  BatchNotFound: 'BATCH_NOT_FOUND',
  BatchCancelled: 'BATCH_CANCELLED',
  InvalidMeasurement: 'INVALID_MEASUREMENT',
  InvalidSuperpose: 'INVALID_SUPERPOSE',
  MdSessionNotFound: 'MD_SESSION_NOT_FOUND',
  InvalidMdInput: 'INVALID_MD_INPUT',
  RequiresLiveWindow: 'REQUIRES_LIVE_WINDOW',
  AccessDenied: 'ACCESS_DENIED',
  SessionLost: 'SESSION_LOST',
  RevisionConflict: 'REVISION_CONFLICT',
  InvalidProjectArchive: 'INVALID_PROJECT_ARCHIVE',
  ProjectIntegrityFailed: 'PROJECT_INTEGRITY_FAILED',
  ApprovalRequired: 'APPROVAL_REQUIRED',
  ApprovalDenied: 'APPROVAL_DENIED',
  ApprovalExpired: 'APPROVAL_EXPIRED',
  PolicyDenied: 'POLICY_DENIED',
  CampaignEmptyTarget: 'CAMPAIGN_EMPTY_TARGET',
  CampaignApoBlindUnconfirmed: 'CAMPAIGN_APO_BLIND_UNCONFIRMED',
  CampaignUnresolvedSet: 'CAMPAIGN_UNRESOLVED_SET',
});

const VALID_ERROR_CODES = new Set(Object.values(KiteErrorCode));
const VALID_PROFILES = new Set([
  KiteProfile.Hop,
  KiteProfile.Cruise,
  KiteProfile.Soar,
  KiteProfile.Apex,
  KiteProfile.ApexPlus,
]);
const VALID_AFFINITY_MODES = new Set(Object.values(AffinityMode));
const VALID_AFFINITY_MSA_MODES = new Set(Object.values(AffinityMsaMode));
const VALID_PIPELINES = new Set(Object.values(ApexPipeline));
const VALID_POCKET_FORMATS = new Set(Object.values(PocketFormat));
const VALID_SCORING_FUNCTIONS = new Set(Object.values(ScoringFunction));
const VALID_COMPUTE_DEVICES = new Set([ComputeDevice.Auto, ComputeDevice.Cpu, ComputeDevice.Cuda]);
const VALID_WATER_RETENTION = new Set(Object.values(WaterRetention));
const VALID_COFACTOR_RETENTION = new Set(Object.values(CofactorRetention));
const VALID_METAL_RETENTION = new Set(Object.values(MetalRetention));
const VALID_PROTONATION_MODES = new Set(Object.values(ProtonationMode));
const VALID_FLEX_MODES = new Set(Object.values(FlexibleSideChainMode));
const VALID_EXECUTION_PROFILES = new Set([
  ExecutionProfile.Auto,
  ExecutionProfile.ExternalBinary,
]);
const VALID_EXTERNAL_PROTOCOLS = new Set(Object.values(ExternalBinaryProtocol));

const SEARCH_KEYS = Object.freeze([
  'kite3_grid_lbfgs',
  'qvina_mc_bfgs',
  'gnina_physics_search',
  'kite_ga_chemplp',
]);

export const PROFILE_ENGINE_PRESETS = Object.freeze({
  [KiteProfile.Hop]: Object.freeze({
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: false,
    gnina_physics_search: false,
    kite_ga_chemplp: false,
  }),
  [KiteProfile.Cruise]: Object.freeze({
    kite3_grid_lbfgs: false,
    qvina_mc_bfgs: true,
    gnina_physics_search: false,
    kite_ga_chemplp: true,
  }),
  [KiteProfile.Soar]: Object.freeze({
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: false,
    kite_ga_chemplp: true,
  }),
  [KiteProfile.Apex]: Object.freeze({
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: true,
    kite_ga_chemplp: true,
  }),
  [KiteProfile.ApexPlus]: Object.freeze({
    kite3_grid_lbfgs: true,
    qvina_mc_bfgs: true,
    gnina_physics_search: true,
    kite_ga_chemplp: true,
  }),
});

export class KiteStudioError extends Error {
  /**
   * @param {Object} [opts]
   * @param {string} [opts.code]
   * @param {string} [opts.message]
   * @param {string|null} [opts.field]
   * @param {string|null} [opts.detail]
   * @param {number|null} [opts.status]
   */
  constructor({
    code = KiteErrorCode.InternalError,
    message = 'KITE Studio error',
    field = null,
    detail = null,
    status = null,
  } = {}) {
    super(message);
    this.name = 'KiteStudioError';
    this.code = code;
    this.field = field ?? null;
    this.detail = detail ?? null;
    this.status = status ?? null;
  }
}

function inferErrorCodeFromStatus(httpStatus) {
  if (httpStatus === 404) return KiteErrorCode.ComplexNotFound;
  if (httpStatus === 422) return KiteErrorCode.InvalidDockingConfig;
  if (httpStatus === 502) return KiteErrorCode.ExternalBinaryFailed;
  if (httpStatus === 503) return KiteErrorCode.UnavailableKiteBinary;
  if (httpStatus === 400) return KiteErrorCode.InvalidDockingConfig;
  return KiteErrorCode.InternalError;
}

/**
 * Normalize backend/Tauri/HTTP errors into a canonical KiteStudioError.
 * @param {unknown} err
 * @param {number|null} [httpStatus=null]
 * @returns {KiteStudioError}
 */
export function normalizeBridgeError(err, httpStatus = null) {
  if (err instanceof KiteStudioError) {
    if (httpStatus !== null && err.status === null) {
      return new KiteStudioError({
        code: err.code,
        message: err.message,
        field: err.field,
        detail: err.detail,
        status: httpStatus,
      });
    }
    return err;
  }

  if (typeof err === 'string') {
    const trimmed = err.trim();
    if (trimmed.startsWith('{')) {
      try {
        return normalizeBridgeError(JSON.parse(trimmed), httpStatus);
      } catch {
        // Fall through to string handling
      }
    }
    const bracketMatch = /^\[([A-Z0-9_]+)\]\s*(.+)$/s.exec(trimmed);
    if (bracketMatch && VALID_ERROR_CODES.has(bracketMatch[1])) {
      return new KiteStudioError({
        code: bracketMatch[1],
        message: bracketMatch[2].trim(),
        status: httpStatus,
      });
    }
    return new KiteStudioError({
      code: inferErrorCodeFromStatus(httpStatus),
      message: trimmed || 'Unknown KITE Studio error',
      status: httpStatus,
    });
  }

  if (err && typeof err === 'object') {
    const obj = /** @type {Record<string, any>} */ (err);
    if (obj.error && typeof obj.error === 'object') {
      const inner = obj.error;
      const code = VALID_ERROR_CODES.has(inner.code)
        ? inner.code
        : inferErrorCodeFromStatus(httpStatus);
      return new KiteStudioError({
        code,
        message: String(inner.message || obj.message || 'Backend request failed'),
        field: inner.field ?? null,
        detail: inner.detail ?? null,
        status: httpStatus ?? obj.status ?? null,
      });
    }

    if (typeof obj.code === 'string' && VALID_ERROR_CODES.has(obj.code)) {
      return new KiteStudioError({
        code: obj.code,
        message: String(obj.message || 'Backend request failed'),
        field: obj.field ?? null,
        detail: obj.detail ?? null,
        status: httpStatus ?? obj.status ?? null,
      });
    }

    if (typeof obj.message === 'string') {
      const parsedFromMessage = normalizeBridgeError(obj.message, httpStatus);
      return new KiteStudioError({
        code:
          parsedFromMessage.code !== KiteErrorCode.InternalError || httpStatus === null
            ? parsedFromMessage.code
            : inferErrorCodeFromStatus(httpStatus),
        message: parsedFromMessage.message,
        field: obj.field ?? parsedFromMessage.field ?? null,
        detail: obj.detail ?? parsedFromMessage.detail ?? null,
        status: httpStatus ?? obj.status ?? null,
      });
    }
  }

  return new KiteStudioError({
    code: inferErrorCodeFromStatus(httpStatus),
    message: err ? String(err) : 'Unknown KITE Studio error',
    status: httpStatus,
  });
}

export function createDefaultAffinityConfig(enabled = false) {
  return {
    enabled: Boolean(enabled),
    mode: AffinityMode.Hybrid,
    top_k: 3,
    msa_mode: AffinityMsaMode.QueryOnly,
    msa_files: [],
    msa_paths: [],
    ignore_hetatm: false,
    no_augment: false,
    top_n_ligands: null,
    weights_path: null,
    affinity_seed: null,
    msa_cache_dir: null,
    max_msa_seqs: null,
    ligand_resname: null,
  };
}

export function normalizeAffinityConfig(raw, defaultEnabled = false) {
  if (raw === null || raw === undefined) return null;
  const src = typeof raw === 'object' ? raw : {};
  const rawMode = String(src.mode ?? AffinityMode.Hybrid).trim().toLowerCase();
  const mode = rawMode === AffinityMode.Standard ? AffinityMode.Standard : AffinityMode.Hybrid;

  const rawTopK = src.top_k !== undefined ? src.top_k : src.topK;
  let topK;
  if (rawTopK === null || String(rawTopK ?? '').trim().toLowerCase() === 'all') {
    topK = null;
  } else if (rawTopK === undefined || String(rawTopK).trim() === '') {
    topK = 3;
  } else {
    topK = Number(rawTopK);
  }

  const rawTopNLig = src.top_n_ligands !== undefined ? src.top_n_ligands : src.topNLigands;
  let topNLigands = null;
  if (
    rawTopNLig !== null &&
    rawTopNLig !== undefined &&
    String(rawTopNLig).trim() !== '' &&
    String(rawTopNLig).trim().toLowerCase() !== 'all'
  ) {
    topNLigands = Number(rawTopNLig);
  }

  const rawMsaMode = String(
    src.msa_mode ?? src.msaMode ?? AffinityMsaMode.QueryOnly
  )
    .trim()
    .toLowerCase();
  const msaMode = VALID_AFFINITY_MSA_MODES.has(rawMsaMode)
    ? rawMsaMode
    : AffinityMsaMode.QueryOnly;

  const msaFiles = Array.isArray(src.msa_files ?? src.msaFiles)
    ? (src.msa_files ?? src.msaFiles)
        .filter((f) => f && typeof f.content === 'string' && f.content.trim())
        .map((f) => ({
          filename: String(f.filename ?? 'alignment.a3m').trim() || 'alignment.a3m',
          content: f.content,
        }))
    : [];

  const msaPaths = Array.isArray(src.msa_paths ?? src.msaPaths)
    ? (src.msa_paths ?? src.msaPaths).map((s) => String(s).trim()).filter(Boolean)
    : [];

  const optStr = (v) => {
    if (v === null || v === undefined) return null;
    const s = String(v).trim();
    return s.length > 0 ? s : null;
  };
  const optInt = (v) => {
    if (v === null || v === undefined || String(v).trim() === '') return null;
    const n = Number(v);
    return Number.isFinite(n) ? Math.trunc(n) : NaN;
  };

  return {
    enabled: src.enabled !== undefined ? Boolean(src.enabled) : Boolean(defaultEnabled),
    mode,
    top_k: topK,
    msa_mode: msaMode,
    msa_files: msaFiles,
    msa_paths: msaPaths,
    ignore_hetatm: Boolean(src.ignore_hetatm ?? src.ignoreHetatm ?? false),
    no_augment: Boolean(src.no_augment ?? src.noAugment ?? false),
    top_n_ligands: topNLigands,
    weights_path: optStr(src.weights_path ?? src.weightsPath),
    affinity_seed: optInt(src.affinity_seed ?? src.affinitySeed),
    msa_cache_dir: optStr(src.msa_cache_dir ?? src.msaCacheDir),
    max_msa_seqs: optInt(src.max_msa_seqs ?? src.maxMsaSeqs),
    ligand_resname: optStr(src.ligand_resname ?? src.ligandResname),
  };
}

export function supportsApexPlus(caps) {
  return Boolean(caps?.supports_apex_plus);
}

export function supportsBoltz2Affinity(caps) {
  return Boolean(caps?.supports_boltz2_affinity);
}

export function supportsUniversalRescore(caps) {
  return Boolean(caps?.supports_universal_rescore || caps?.resolved_affinity_bin_path);
}

export function createDefaultPrepConfig() {
  return {
    water_retention: WaterRetention.StripBulk,
    cofactor_retention: CofactorRetention.RetainAll,
    metal_retention: MetalRetention.RetainAndCoordinate,
    protonation_mode: ProtonationMode.PhysiologicalPh74,
    flexible_side_chains: {
      mode: FlexibleSideChainMode.Rigid,
      residues: [],
      max_residues: 4,
    },
    ligand: {
      strip_explicit_h: true,
      assign_partial_charges: true,
      allow_torsion_sampling: true,
    },
  };
}

export function createDefaultPreparedInputsConfig() {
  return {
    vina_receptor_pdbqt: null,
    vina_ligand_pdbqt: null,
    ga_receptor_pdbqt: null,
    gnina_reference_sdf: null,
    ga_reference_sdf: null,
    pass_cnn_receptor_pdb: true,
  };
}

export function createDefaultDockingConfig() {
  return {
    ligand_id: null,
    pipeline: ApexPipeline.Dock,
    num_modes: 10,
    export_all_poses: false,
    exhaustiveness: 8,
    seed: 42,
    profile: KiteProfile.Apex,
    search: { ...PROFILE_ENGINE_PRESETS[KiteProfile.Apex] },
    scoring: {
      scoring_function: ScoringFunction.ApexConsensus,
      vdw_dispersion: true,
      hbond: true,
      hydrophobic: true,
      electrostatic: true,
      metal_coordination: true,
      torsional_penalty: true,
    },
    runtime: {
      threads: 0,
      resources_pct: 80,
      compute_device: ComputeDevice.Auto,
      use_calibration: false,
      calibration_file: null,
      ort_dylib_path: null,
      cuda_visible_devices: null,
      cnn_model_dir: null,
      mmff94_data_path: null,
    },
    prep: createDefaultPrepConfig(),
    prepared_inputs: createDefaultPreparedInputsConfig(),
    execution: {
      profile: ExecutionProfile.Auto,
      kite_bin_path: null,
      vina_bin_path: null,
      protocol: ExternalBinaryProtocol.KiteCli,
      timeout_secs: 600,
      pocket_format: PocketFormat.BoxJson,
    },
  };
}

/**
 * Apply a KITE profile preset onto a docking config without mutating the input.
 * @param {Record<string, any>|null|undefined} config
 * @param {string} profile
 */
export function applyProfilePreset(config, profile) {
  const base = config ? structuredCloneSafe(config) : createDefaultDockingConfig();
  const normalizedProfile = String(profile ?? KiteProfile.Apex).trim().toLowerCase();
  const preset = PROFILE_ENGINE_PRESETS[normalizedProfile];
  if (preset) {
    return {
      ...base,
      profile: normalizedProfile,
      search: { ...preset },
    };
  }
  return {
    ...base,
    profile: normalizedProfile === KiteProfile.Custom ? KiteProfile.Custom : normalizedProfile,
    search: base.search ? { ...base.search } : { ...PROFILE_ENGINE_PRESETS[KiteProfile.Apex] },
  };
}

function structuredCloneSafe(value) {
  return JSON.parse(JSON.stringify(value));
}

function searchMatchesPreset(search, preset) {
  if (!search || !preset) return false;
  return SEARCH_KEYS.every((k) => Boolean(search[k]) === Boolean(preset[k]));
}

function normalizeGridBox(rawBox) {
  if (!rawBox || typeof rawBox !== 'object') {
    return {
      center: [0, 0, 0],
      size: [20, 20, 20],
      padding_angstrom: 4.0,
    };
  }
  const center = Array.isArray(rawBox.center)
    ? rawBox.center.map((v) => Number(v))
    : [0, 0, 0];
  const size = Array.isArray(rawBox.size)
    ? rawBox.size.map((v) => Number(v))
    : [20, 20, 20];
  const rawPadding =
    rawBox.padding_angstrom !== undefined
      ? rawBox.padding_angstrom
      : rawBox.paddingAngstrom !== undefined
        ? rawBox.paddingAngstrom
        : 4.0;
  return {
    center,
    size,
    padding_angstrom: Number(rawPadding),
  };
}

function normalizePrepConfig(rawPrep) {
  const defaults = createDefaultPrepConfig();
  if (!rawPrep || typeof rawPrep !== 'object') return defaults;

  const flex = rawPrep.flexible_side_chains || rawPrep.flexibleSideChains || {};
  const lig = rawPrep.ligand || {};

  let residues = defaults.flexible_side_chains.residues;
  if (Array.isArray(flex.residues)) {
    residues = flex.residues.map((r) => String(r).trim()).filter(Boolean);
  } else if (typeof flex.residues === 'string') {
    residues = flex.residues
      .split(/[\s,;]+/)
      .map((s) => s.trim())
      .filter(Boolean);
  }

  const rawMaxRes =
    flex.max_residues !== undefined
      ? flex.max_residues
      : flex.maxResidues !== undefined
        ? flex.maxResidues
        : defaults.flexible_side_chains.max_residues;

  return {
    water_retention: String(
      rawPrep.water_retention ?? rawPrep.waterRetention ?? defaults.water_retention
    ).toLowerCase(),
    cofactor_retention: String(
      rawPrep.cofactor_retention ?? rawPrep.cofactorRetention ?? defaults.cofactor_retention
    ).toLowerCase(),
    metal_retention: String(
      rawPrep.metal_retention ?? rawPrep.metalRetention ?? defaults.metal_retention
    ).toLowerCase(),
    protonation_mode: String(
      rawPrep.protonation_mode ?? rawPrep.protonationMode ?? defaults.protonation_mode
    ).toLowerCase(),
    flexible_side_chains: {
      mode: String(flex.mode ?? defaults.flexible_side_chains.mode).toLowerCase(),
      residues,
      max_residues: Number(rawMaxRes),
    },
    ligand: {
      strip_explicit_h:
        lig.strip_explicit_h !== undefined
          ? Boolean(lig.strip_explicit_h)
          : lig.stripExplicitH !== undefined
            ? Boolean(lig.stripExplicitH)
            : defaults.ligand.strip_explicit_h,
      assign_partial_charges:
        lig.assign_partial_charges !== undefined
          ? Boolean(lig.assign_partial_charges)
          : lig.assignPartialCharges !== undefined
            ? Boolean(lig.assignPartialCharges)
            : defaults.ligand.assign_partial_charges,
      allow_torsion_sampling:
        lig.allow_torsion_sampling !== undefined
          ? Boolean(lig.allow_torsion_sampling)
          : lig.allowTorsionSampling !== undefined
            ? Boolean(lig.allowTorsionSampling)
            : defaults.ligand.allow_torsion_sampling,
    },
  };
}

/**
 * Normalize a DockingJobSpec (or partial/camelCase input) into the canonical Rust wire schema.
 * Never silently clamps out-of-range numeric values so invalid values trigger validation errors.
 * Automatically switches `profile` to `'custom'` if `search` diverges from the selected preset.
 * @param {Record<string, any>} [input]
 */
function normalizeInlinePayload(raw, defaultFilename) {
  if (!raw || typeof raw !== 'object') return null;
  const content = typeof raw.content === 'string' ? raw.content : '';
  if (!content.trim()) return null;
  const filename = String(raw.filename ?? '').trim() || defaultFilename;
  return { filename, content };
}

function normalizeOptionalString(raw) {
  if (raw === undefined || raw === null) return null;
  const s = String(raw).trim();
  return s.length > 0 ? s : null;
}

export function normalizeDockingSpec(input = {}) {
  const defaults = createDefaultDockingConfig();
  const src = input && typeof input === 'object' ? input : {};

  const complexId =
    src.complex_id !== undefined
      ? String(src.complex_id)
      : src.complexId !== undefined
        ? String(src.complexId)
        : '2HYY';

  const ligandId = normalizeOptionalString(
    src.ligand_id !== undefined ? src.ligand_id : src.ligandId
  );

  const rawGridBox = src.grid_box !== undefined ? src.grid_box : src.gridBox;
  const gridBox = normalizeGridBox(rawGridBox);

  const pipeline = String(src.pipeline ?? defaults.pipeline).trim().toLowerCase();
  const exportAllPoses =
    src.export_all_poses !== undefined
      ? Boolean(src.export_all_poses)
      : src.exportAllPoses !== undefined
        ? Boolean(src.exportAllPoses)
        : defaults.export_all_poses;

  const rawNumModes =
    src.num_modes !== undefined
      ? src.num_modes
      : src.numModes !== undefined
        ? src.numModes
        : defaults.num_modes;
  const rawExhaust = src.exhaustiveness !== undefined ? src.exhaustiveness : defaults.exhaustiveness;
  const rawSeed = src.seed !== undefined ? src.seed : defaults.seed;

  const rawProfileStr =
    src.profile !== undefined && src.profile !== null
      ? String(src.profile).trim().toLowerCase()
      : defaults.profile;
  const profile =
    rawProfileStr === 'apex+' || rawProfileStr === 'apex-plus'
      ? KiteProfile.ApexPlus
      : rawProfileStr;

  const preset = PROFILE_ENGINE_PRESETS[profile] || null;
  let search;
  if (preset) {
    search = { ...preset };
  } else if (src.search && typeof src.search === 'object') {
    search = {
      kite3_grid_lbfgs: Boolean(src.search.kite3_grid_lbfgs),
      qvina_mc_bfgs: Boolean(src.search.qvina_mc_bfgs),
      gnina_physics_search: Boolean(src.search.gnina_physics_search),
      kite_ga_chemplp: Boolean(src.search.kite_ga_chemplp),
    };
  } else {
    search = { ...defaults.search };
  }

  const rawScoring = src.scoring && typeof src.scoring === 'object' ? src.scoring : {};
  const scoring = {
    scoring_function: String(
      rawScoring.scoring_function ??
        rawScoring.scoringFunction ??
        defaults.scoring.scoring_function
    ).toLowerCase(),
    vdw_dispersion:
      rawScoring.vdw_dispersion !== undefined
        ? Boolean(rawScoring.vdw_dispersion)
        : defaults.scoring.vdw_dispersion,
    hbond: rawScoring.hbond !== undefined ? Boolean(rawScoring.hbond) : defaults.scoring.hbond,
    hydrophobic:
      rawScoring.hydrophobic !== undefined
        ? Boolean(rawScoring.hydrophobic)
        : defaults.scoring.hydrophobic,
    electrostatic:
      rawScoring.electrostatic !== undefined
        ? Boolean(rawScoring.electrostatic)
        : defaults.scoring.electrostatic,
    metal_coordination:
      rawScoring.metal_coordination !== undefined
        ? Boolean(rawScoring.metal_coordination)
        : defaults.scoring.metal_coordination,
    torsional_penalty:
      rawScoring.torsional_penalty !== undefined
        ? Boolean(rawScoring.torsional_penalty)
        : defaults.scoring.torsional_penalty,
  };

  const rawRuntime = src.runtime && typeof src.runtime === 'object' ? src.runtime : {};
  const rawDevice = String(
    rawRuntime.compute_device ?? rawRuntime.computeDevice ?? defaults.runtime.compute_device
  )
    .trim()
    .toLowerCase();
  const computeDevice = rawDevice === 'gpu' ? ComputeDevice.Cuda : rawDevice;

  const runtime = {
    threads:
      rawRuntime.threads !== undefined ? Number(rawRuntime.threads) : defaults.runtime.threads,
    resources_pct:
      rawRuntime.resources_pct !== undefined
        ? Number(rawRuntime.resources_pct)
        : rawRuntime.resourcesPct !== undefined
          ? Number(rawRuntime.resourcesPct)
          : defaults.runtime.resources_pct,
    compute_device: computeDevice,
    use_calibration:
      rawRuntime.use_calibration !== undefined
        ? Boolean(rawRuntime.use_calibration)
        : rawRuntime.useCalibration !== undefined
          ? Boolean(rawRuntime.useCalibration)
          : defaults.runtime.use_calibration,
    calibration_file: normalizeOptionalString(
      rawRuntime.calibration_file ?? rawRuntime.calibrationFile
    ),
    ort_dylib_path: normalizeOptionalString(rawRuntime.ort_dylib_path ?? rawRuntime.ortDylibPath),
    cuda_visible_devices: normalizeOptionalString(
      rawRuntime.cuda_visible_devices ?? rawRuntime.cudaVisibleDevices
    ),
    cnn_model_dir: normalizeOptionalString(rawRuntime.cnn_model_dir ?? rawRuntime.cnnModelDir),
    mmff94_data_path: normalizeOptionalString(
      rawRuntime.mmff94_data_path ?? rawRuntime.mmff94DataPath
    ),
  };

  const prep = normalizePrepConfig(src.prep);

  const rawPi =
    src.prepared_inputs && typeof src.prepared_inputs === 'object'
      ? src.prepared_inputs
      : src.preparedInputs && typeof src.preparedInputs === 'object'
        ? src.preparedInputs
        : {};
  const preparedInputs = {
    vina_receptor_pdbqt: normalizeInlinePayload(
      rawPi.vina_receptor_pdbqt ?? rawPi.vinaReceptorPdbqt,
      'vina_receptor.pdbqt'
    ),
    vina_ligand_pdbqt: normalizeInlinePayload(
      rawPi.vina_ligand_pdbqt ?? rawPi.vinaLigandPdbqt,
      'vina_ligand.pdbqt'
    ),
    ga_receptor_pdbqt: normalizeInlinePayload(
      rawPi.ga_receptor_pdbqt ?? rawPi.gaReceptorPdbqt,
      'ga_receptor.pdbqt'
    ),
    gnina_reference_sdf: normalizeInlinePayload(
      rawPi.gnina_reference_sdf ?? rawPi.gninaReferenceSdf,
      'gnina_reference.sdf'
    ),
    ga_reference_sdf: normalizeInlinePayload(
      rawPi.ga_reference_sdf ?? rawPi.gaReferenceSdf,
      'ga_reference.sdf'
    ),
    pass_cnn_receptor_pdb:
      rawPi.pass_cnn_receptor_pdb !== undefined
        ? Boolean(rawPi.pass_cnn_receptor_pdb)
        : rawPi.passCnnReceptorPdb !== undefined
          ? Boolean(rawPi.passCnnReceptorPdb)
          : true,
  };

  const rawExec = src.execution && typeof src.execution === 'object' ? src.execution : {};
  const rawBinPath =
    rawExec.kite_bin_path !== undefined
      ? rawExec.kite_bin_path
      : rawExec.kiteBinPath !== undefined
        ? rawExec.kiteBinPath
        : src.kite_bin_path !== undefined
          ? src.kite_bin_path
          : defaults.execution.kite_bin_path;

  const rawVinaBinPath =
    rawExec.vina_bin_path !== undefined
      ? rawExec.vina_bin_path
      : rawExec.vinaBinPath !== undefined
        ? rawExec.vinaBinPath
        : src.vina_bin_path !== undefined
          ? src.vina_bin_path
          : src.vinaBinPath !== undefined
            ? src.vinaBinPath
            : defaults.execution.vina_bin_path;

  const execution = {
    profile: String(rawExec.profile ?? defaults.execution.profile).toLowerCase(),
    kite_bin_path: normalizeOptionalString(rawBinPath),
    vina_bin_path: normalizeOptionalString(rawVinaBinPath),
    protocol: String(rawExec.protocol ?? defaults.execution.protocol).toLowerCase(),
    timeout_secs:
      rawExec.timeout_secs !== undefined
        ? Number(rawExec.timeout_secs)
        : rawExec.timeoutSecs !== undefined
          ? Number(rawExec.timeoutSecs)
          : defaults.execution.timeout_secs,
    pocket_format: String(
      rawExec.pocket_format ?? rawExec.pocketFormat ?? defaults.execution.pocket_format
    )
      .trim()
      .toLowerCase(),
  };

  const affinity =
    src.affinity !== undefined && src.affinity !== null
      ? normalizeAffinityConfig(src.affinity, Boolean(src.affinity?.enabled))
      : profile === KiteProfile.ApexPlus
        ? createDefaultAffinityConfig(true)
        : null;

  return {
    complex_id: complexId,
    ligand_id: ligandId,
    grid_box: gridBox,
    pipeline,
    num_modes: Number(rawNumModes),
    export_all_poses: exportAllPoses,
    exhaustiveness: Number(rawExhaust),
    seed: Number(rawSeed),
    profile,
    search,
    scoring,
    runtime,
    prep,
    prepared_inputs: preparedInputs,
    execution,
    affinity,
  };
}

/**
 * Validate a DockingJobSpec against backend rules and throw KiteStudioError on violation.
 * @param {Record<string, any>} spec
 */
export function validateDockingSpecClient(spec) {
  if (!spec || typeof spec !== 'object') {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: 'Docking spec must be an object',
    });
  }

  const complexId = typeof spec.complex_id === 'string' ? spec.complex_id.trim() : '';
  if (!complexId || !/^[A-Za-z0-9_-]{1,64}$/.test(complexId)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidComplexId,
      message: `Invalid complex_id "${spec.complex_id ?? ''}"`,
      field: 'complex_id',
    });
  }

  const gb = spec.grid_box;
  if (
    !gb ||
    !Array.isArray(gb.center) ||
    gb.center.length !== 3 ||
    gb.center.some((v) => typeof v !== 'number' || !Number.isFinite(v)) ||
    !Array.isArray(gb.size) ||
    gb.size.length !== 3 ||
    gb.size.some((v) => typeof v !== 'number' || !Number.isFinite(v) || v <= 0 || v > 200) ||
    typeof gb.padding_angstrom !== 'number' ||
    !Number.isFinite(gb.padding_angstrom) ||
    gb.padding_angstrom < 0 ||
    gb.padding_angstrom > 40
  ) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidGridBox,
      message: 'grid_box must have finite center, size in (0, 200] Å, and padding in [0, 40] Å',
      field: 'grid_box',
    });
  }

  if (!VALID_PIPELINES.has(spec.pipeline)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported pipeline "${spec.pipeline}" (expected dock, dock_native, gnina_original, or vina)`,
      field: 'pipeline',
    });
  }

  if (!spec.export_all_poses && (!Number.isInteger(spec.num_modes) || spec.num_modes < 1 || spec.num_modes > 500)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `num_modes must be an integer in 1..=500 when export_all_poses is false (got ${spec.num_modes})`,
      field: 'num_modes',
    });
  }

  if (!Number.isInteger(spec.exhaustiveness) || spec.exhaustiveness < 1 || spec.exhaustiveness > 64) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `exhaustiveness must be an integer in 1..=64 (got ${spec.exhaustiveness})`,
      field: 'exhaustiveness',
    });
  }

  if (!Number.isInteger(spec.seed) || spec.seed < 0) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `seed must be a non-negative integer (got ${spec.seed})`,
      field: 'seed',
    });
  }

  if (!VALID_PROFILES.has(spec.profile)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message:
        spec.profile === KiteProfile.Custom
          ? 'Custom profile is not supported by external KITE Apex CLI; select hop, cruise, soar, apex, or apex_plus'
          : `Unsupported profile "${spec.profile}"`,
      field: 'profile',
    });
  }
  if (spec.profile === KiteProfile.ApexPlus && spec.pipeline !== ApexPipeline.Dock) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: 'Apex+ profile requires the external KITE Apex (`dock`) pipeline',
      field: 'profile',
    });
  }
  if (spec.affinity && spec.affinity.enabled) {
    const aff = spec.affinity;
    if (!VALID_AFFINITY_MODES.has(aff.mode)) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: `Unsupported affinity.mode "${aff.mode}"`,
        field: 'affinity.mode',
      });
    }
    if (
      aff.top_k !== null &&
      (!Number.isInteger(aff.top_k) || aff.top_k < 1 || aff.top_k > 500)
    ) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: `affinity.top_k must be null or an integer in 1..=500 (got ${aff.top_k})`,
        field: 'affinity.top_k',
      });
    }
    if (
      aff.top_n_ligands !== null &&
      aff.top_n_ligands !== undefined &&
      (!Number.isInteger(aff.top_n_ligands) ||
        aff.top_n_ligands < 1 ||
        aff.top_n_ligands > 10000)
    ) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: `affinity.top_n_ligands must be null or an integer in 1..=10000 (got ${aff.top_n_ligands})`,
        field: 'affinity.top_n_ligands',
      });
    }
    if (
      aff.max_msa_seqs !== null &&
      aff.max_msa_seqs !== undefined &&
      (!Number.isInteger(aff.max_msa_seqs) ||
        aff.max_msa_seqs < 1 ||
        aff.max_msa_seqs > 16384)
    ) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: `affinity.max_msa_seqs must be an integer in 1..=16384 (got ${aff.max_msa_seqs})`,
        field: 'affinity.max_msa_seqs',
      });
    }
    if (
      aff.ligand_resname &&
      !/^[a-zA-Z0-9]{1,4}$/.test(String(aff.ligand_resname).trim())
    ) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: `affinity.ligand_resname must be 1..=4 ASCII alphanumeric chars (got "${aff.ligand_resname}")`,
        field: 'affinity.ligand_resname',
      });
    }
    if (!VALID_AFFINITY_MSA_MODES.has(aff.msa_mode)) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: `Unsupported affinity.msa_mode "${aff.msa_mode}"`,
        field: 'affinity.msa_mode',
      });
    }
    if (
      aff.msa_mode === AffinityMsaMode.LocalA3m &&
      (!Array.isArray(aff.msa_files) || aff.msa_files.length === 0) &&
      (!Array.isArray(aff.msa_paths) || aff.msa_paths.length === 0)
    ) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: 'LocalA3m MSA mode requires at least one .a3m file or local path',
        field: 'affinity.msa_mode',
      });
    }
    if (aff.msa_mode === AffinityMsaMode.LocalA3m) {
      const validExt = (p) => /\.a3m(\.gz)?$/i.test(String(p || '').trim());
      for (const p of aff.msa_paths || []) {
        if (!validExt(p)) {
          throw new KiteStudioError({
            code: KiteErrorCode.InvalidDockingConfig,
            message: `Local MSA path "${p}" must end with .a3m or .a3m.gz`,
            field: 'affinity.msa_paths',
          });
        }
      }
      for (const f of aff.msa_files || []) {
        if (!validExt(f?.filename)) {
          throw new KiteStudioError({
            code: KiteErrorCode.InvalidDockingConfig,
            message: `Local MSA file "${f?.filename}" must end with .a3m or .a3m.gz`,
            field: 'affinity.msa_files',
          });
        }
      }
    }
  }

  const pi = spec.prepared_inputs || {};
  const hasRef = Boolean(pi.gnina_reference_sdf || pi.ga_reference_sdf);
  if (
    hasRef &&
    (!pi.vina_receptor_pdbqt ||
      !pi.vina_ligand_pdbqt ||
      !pi.ga_receptor_pdbqt ||
      !pi.gnina_reference_sdf ||
      !pi.ga_reference_sdf)
  ) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: '--reference-ligands requires both --vina-pdbqt (receptor & ligand) and --ga-receptor-pdbqt',
      field: 'prepared_inputs',
    });
  }
  if (
    spec.pipeline === ApexPipeline.Dock &&
    Boolean(pi.vina_receptor_pdbqt) !== Boolean(pi.vina_ligand_pdbqt)
  ) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: '--vina-pdbqt requires both receptor PDBQT and query ligand PDBQT',
      field: 'prepared_inputs',
    });
  }

  const sc = spec.scoring;
  if (!sc || !VALID_SCORING_FUNCTIONS.has(sc.scoring_function)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported scoring function "${sc?.scoring_function}"`,
      field: 'scoring.scoring_function',
    });
  }
  if (
    !sc.vdw_dispersion &&
    !sc.hbond &&
    !sc.hydrophobic &&
    !sc.electrostatic &&
    !sc.metal_coordination
  ) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: 'At least one non-torsional scoring energy term must be enabled',
      field: 'scoring',
    });
  }

  const rt = spec.runtime;
  if (!rt || !Number.isInteger(rt.threads) || rt.threads < 0 || rt.threads > 64) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `runtime.threads must be an integer in 0..=64 (got ${rt?.threads})`,
      field: 'runtime.threads',
    });
  }
  if (!Number.isInteger(rt.resources_pct) || rt.resources_pct < 1 || rt.resources_pct > 100) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `runtime.resources_pct must be an integer in 1..=100 (got ${rt?.resources_pct})`,
      field: 'runtime.resources_pct',
    });
  }
  if (!VALID_COMPUTE_DEVICES.has(rt.compute_device)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported compute_device "${rt.compute_device}"`,
      field: 'runtime.compute_device',
    });
  }

  const prep = spec.prep;
  if (!prep || !VALID_WATER_RETENTION.has(prep.water_retention)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported water_retention "${prep?.water_retention}"`,
      field: 'prep.water_retention',
    });
  }
  if (!VALID_COFACTOR_RETENTION.has(prep.cofactor_retention)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported cofactor_retention "${prep.cofactor_retention}"`,
      field: 'prep.cofactor_retention',
    });
  }
  if (!VALID_METAL_RETENTION.has(prep.metal_retention)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported metal_retention "${prep.metal_retention}"`,
      field: 'prep.metal_retention',
    });
  }
  if (!VALID_PROTONATION_MODES.has(prep.protonation_mode)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported protonation_mode "${prep.protonation_mode}"`,
      field: 'prep.protonation_mode',
    });
  }

  const flex = prep.flexible_side_chains;
  if (!flex || !VALID_FLEX_MODES.has(flex.mode)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported flexible_side_chains.mode "${flex?.mode}"`,
      field: 'prep.flexible_side_chains.mode',
    });
  }
  if (!Number.isInteger(flex.max_residues) || flex.max_residues < 0 || flex.max_residues > 12) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `prep.flexible_side_chains.max_residues must be an integer in 0..=12 (got ${flex.max_residues})`,
      field: 'prep.flexible_side_chains.max_residues',
    });
  }
  if (flex.mode === FlexibleSideChainMode.ExplicitResidues) {
    if (!Array.isArray(flex.residues) || flex.residues.length === 0 || flex.residues.length > 12) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: 'Explicit flexible side-chain mode requires 1..=12 CHAIN:RESSEQ entries',
        field: 'prep.flexible_side_chains.residues',
      });
    }
    for (const item of flex.residues) {
      if (typeof item !== 'string' || !/^[A-Za-z0-9_]+:-?\d+$/.test(item.trim())) {
        throw new KiteStudioError({
          code: KiteErrorCode.InvalidDockingConfig,
          message: `Invalid flexible residue specifier "${item}"; expected CHAIN:RESSEQ (e.g. A:25)`,
          field: 'prep.flexible_side_chains.residues',
        });
      }
    }
  }

  const exec = spec.execution;
  if (!exec || !VALID_EXECUTION_PROFILES.has(exec.profile)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message:
        exec?.profile === ExecutionProfile.BuiltinApex
          ? 'Built-in docking engine has been removed; KITE Studio invokes the external `kite` CLI exclusively'
          : `Unsupported execution.profile "${exec?.profile}"`,
      field: 'execution.profile',
    });
  }
  if (!VALID_EXTERNAL_PROTOCOLS.has(exec.protocol)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported execution.protocol "${exec.protocol}"`,
      field: 'execution.protocol',
    });
  }
  if (!VALID_POCKET_FORMATS.has(exec.pocket_format)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `Unsupported execution.pocket_format "${exec.pocket_format}"`,
      field: 'execution.pocket_format',
    });
  }
  if (!Number.isInteger(exec.timeout_secs) || exec.timeout_secs < 1 || exec.timeout_secs > 7200) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `execution.timeout_secs must be an integer in 1..=7200 (got ${exec.timeout_secs})`,
      field: 'execution.timeout_secs',
    });
  }

  return spec;
}

const VALID_ATOM_SOURCES = new Set(Object.values(AtomSourceKind));
const VALID_MEASUREMENT_KINDS = new Set(Object.values(MeasurementKind));
const VALID_SUPERPOSE_MODES = new Set(Object.values(SuperposeMode));

/**
 * Normalize a SuperposeRequest into the canonical Rust wire schema.
 * @param {Record<string, any>} [input]
 */
export function normalizeSuperposeRequest(input = {}) {
  const src = input && typeof input === 'object' ? input : {};
  const referenceId = String(src.reference_id ?? src.referenceId ?? '').trim();
  const mobileId = String(src.mobile_id ?? src.mobileId ?? '').trim();

  const cleanOpt = (a, b) => {
    const raw = src[a] !== undefined ? src[a] : src[b];
    if (raw === null || raw === undefined) return null;
    const trimmed = String(raw).trim();
    return trimmed ? trimmed : null;
  };

  const rawMode = String(src.mode ?? SuperposeMode.CaSequence).trim().toLowerCase();
  const mode = rawMode || SuperposeMode.CaSequence;

  const rawPrune = src.iterative_prune !== undefined ? src.iterative_prune : src.iterativePrune;
  const iterativePrune = rawPrune === undefined ? true : Boolean(rawPrune);

  const rawCutoff =
    src.prune_cutoff_angstrom !== undefined ? src.prune_cutoff_angstrom : src.pruneCutoffAngstrom;
  const pruneCutoffAngstrom =
    rawCutoff === undefined || rawCutoff === null || rawCutoff === '' ? 2.0 : Number(rawCutoff);

  const rawCentered =
    src.reference_centered_ligand_coords ?? src.referenceCenteredLigandCoords ?? null;
  let referenceCenteredLigandCoords = null;
  if (Array.isArray(rawCentered)) {
    referenceCenteredLigandCoords = rawCentered.map((v) => Number(v));
  } else if (ArrayBuffer.isView(rawCentered)) {
    referenceCenteredLigandCoords = Array.from(rawCentered).map((v) => Number(v));
  }

  return {
    reference_id: referenceId,
    mobile_id: mobileId,
    reference_chain: cleanOpt('reference_chain', 'referenceChain'),
    mobile_chain: cleanOpt('mobile_chain', 'mobileChain'),
    mode,
    iterative_prune: iterativePrune,
    prune_cutoff_angstrom: pruneCutoffAngstrom,
    reference_ligand_id: cleanOpt('reference_ligand_id', 'referenceLigandId'),
    reference_centered_ligand_coords: referenceCenteredLigandCoords,
  };
}

/**
 * Validate a SuperposeRequest against backend rules and throw KiteStudioError on violation.
 * @param {Record<string, any>} req
 */
export function validateSuperposeRequestClient(req) {
  if (!req || typeof req !== 'object') {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidSuperpose,
      message: 'Superpose request must be an object',
    });
  }
  const refId = typeof req.reference_id === 'string' ? req.reference_id.trim() : '';
  if (!refId || !/^[A-Za-z0-9_-]{1,64}$/.test(refId)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidComplexId,
      message: `Invalid reference_id "${req.reference_id ?? ''}"`,
      field: 'reference_id',
    });
  }
  const mobId = typeof req.mobile_id === 'string' ? req.mobile_id.trim() : '';
  if (!mobId || !/^[A-Za-z0-9_-]{1,64}$/.test(mobId)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidComplexId,
      message: `Invalid mobile_id "${req.mobile_id ?? ''}"`,
      field: 'mobile_id',
    });
  }
  if (!VALID_SUPERPOSE_MODES.has(req.mode)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidSuperpose,
      message: `Unsupported superpose mode "${req.mode}"`,
      field: 'mode',
    });
  }
  if (
    !Number.isFinite(req.prune_cutoff_angstrom) ||
    req.prune_cutoff_angstrom < 0.5 ||
    req.prune_cutoff_angstrom > 20.0
  ) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidSuperpose,
      message: `prune_cutoff_angstrom must be finite in 0.5..=20.0 (got ${req.prune_cutoff_angstrom})`,
      field: 'prune_cutoff_angstrom',
    });
  }
  return req;
}

/**
 * Normalize a MeasureGeometryRequest into the canonical Rust wire schema.
 * @param {Record<string, any>} [input]
 */
export function normalizeMeasureGeometryRequest(input = {}) {
  const src = input && typeof input === 'object' ? input : {};
  const complexId = String(src.complex_id ?? src.complexId ?? '').trim();
  const kind = String(src.kind ?? MeasurementKind.Distance).trim().toLowerCase();
  const rawAtoms = Array.isArray(src.atoms) ? src.atoms : [];
  const atoms = rawAtoms.map((a) => {
    const item = a && typeof a === 'object' ? a : {};
    const rawCoords = item.coords_override ?? item.coordsOverride ?? item.coords ?? null;
    const coordsOverride = Array.isArray(rawCoords) && rawCoords.length === 3
      ? rawCoords.map((v) => Number(v))
      : null;
    const rawIdx = item.atom_index ?? item.atomIndex;
    const rawSource = String(item.source ?? AtomSourceKind.Receptor).trim().toLowerCase();
    const isCrystalRefSource =
      rawSource === 'crystal-ligand' ||
      rawSource === 'crystal_ligand' ||
      rawSource === 'crystalligand';
    const rawResName =
      item.res_name != null || item.resName != null
        ? String(item.res_name ?? item.resName).trim()
        : null;
    let resName = rawResName;
    if (isCrystalRefSource) {
      const baseRes = rawResName || 'LIG';
      resName = baseRes.endsWith('(Cryst)') ? baseRes : `${baseRes}(Cryst)`;
    }
    return {
      source: isCrystalRefSource ? AtomSourceKind.Ligand : rawSource,
      chain: String(item.chain ?? 'A').trim(),
      res_seq: Number(item.res_seq ?? item.resSeq ?? 0),
      atom_name: String(item.atom_name ?? item.atomName ?? '').trim(),
      res_name: resName,
      atom_index: rawIdx !== undefined && rawIdx !== null ? Number(rawIdx) : null,
      coords_override: coordsOverride,
    };
  });

  const rawLigId = src.ligand_id ?? src.ligandId ?? null;
  const ligandId = rawLigId !== null && rawLigId !== undefined && String(rawLigId).trim()
    ? String(rawLigId).trim()
    : null;

  const rawCentered = src.centered_ligand_coords ?? src.centeredLigandCoords ?? null;
  let centeredLigandCoords = null;
  if (Array.isArray(rawCentered)) {
    centeredLigandCoords = rawCentered.map((v) => Number(v));
  } else if (ArrayBuffer.isView(rawCentered)) {
    centeredLigandCoords = Array.from(rawCentered);
  }

  return {
    complex_id: complexId,
    kind,
    atoms,
    ligand_id: ligandId,
    centered_ligand_coords: centeredLigandCoords,
  };
}

/**
 * Validate a MeasureGeometryRequest against backend rules and throw KiteStudioError on violation.
 * @param {Record<string, any>} req
 */
export function validateMeasureGeometryRequestClient(req) {
  if (!req || typeof req !== 'object') {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMeasurement,
      message: 'Measurement request must be an object',
    });
  }

  const complexId = typeof req.complex_id === 'string' ? req.complex_id.trim() : '';
  if (!complexId || !/^[A-Za-z0-9_-]{1,64}$/.test(complexId)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidComplexId,
      message: `Invalid complex_id "${req.complex_id ?? ''}"`,
      field: 'complex_id',
    });
  }

  if (!VALID_MEASUREMENT_KINDS.has(req.kind)) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMeasurement,
      message: `Unsupported measurement kind "${req.kind}"`,
      field: 'kind',
    });
  }

  const expectedAtoms = req.kind === MeasurementKind.Angle ? 3 : 2;
  if (!Array.isArray(req.atoms) || req.atoms.length !== expectedAtoms) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidMeasurement,
      message: `${req.kind} measurement requires exactly ${expectedAtoms} atoms (got ${req.atoms?.length ?? 0})`,
      field: 'atoms',
    });
  }

  for (let i = 0; i < req.atoms.length; i++) {
    const atom = req.atoms[i];
    if (!atom || !VALID_ATOM_SOURCES.has(atom.source)) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidMeasurement,
        message: `Unsupported atom source "${atom?.source}" at index ${i}`,
        field: 'atoms',
      });
    }
    if (
      atom.coords_override !== null &&
      atom.coords_override !== undefined &&
      (!Array.isArray(atom.coords_override) ||
        atom.coords_override.length !== 3 ||
        atom.coords_override.some((v) => typeof v !== 'number' || !Number.isFinite(v)))
    ) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidMeasurement,
        message: `Invalid coords_override at atom index ${i}`,
        field: 'atoms',
      });
    }
  }

  return req;
}

/**
 * Normalize a BatchDockingSpec into the canonical Rust wire schema.
 * @param {Record<string, any>} [input]
 */
export function normalizeBatchDockingSpec(input = {}) {
  const src = input && typeof input === 'object' ? input : {};
  const base = normalizeDockingSpec(src);
  const rawLigands = Array.isArray(src.ligand_ids)
    ? src.ligand_ids
    : Array.isArray(src.ligandIds)
      ? src.ligandIds
      : [];
  const ligandIds = [];
  const seen = new Set();
  for (const raw of rawLigands) {
    const id = String(raw ?? '').trim();
    if (id && !seen.has(id)) {
      seen.add(id);
      ligandIds.push(id);
    }
  }
  const rawParallel =
    src.parallel_jobs !== undefined ? src.parallel_jobs : src.parallelJobs;
  const parallelJobs =
    rawParallel === undefined || rawParallel === null || String(rawParallel).trim() === ''
      ? null
      : Number(rawParallel);
  const idempotencyKey = normalizeOptionalString(
    src.idempotency_key !== undefined ? src.idempotency_key : src.idempotencyKey
  );
  return {
    ...base,
    ligand_ids: ligandIds,
    parallel_jobs: parallelJobs,
    idempotency_key: idempotencyKey,
  };
}

/**
 * Validate a BatchDockingSpec against backend rules and throw KiteStudioError on violation.
 * @param {Record<string, any>} spec
 */
export function validateBatchDockingSpecClient(spec) {
  validateDockingSpecClient(spec);
  if (
    spec.parallel_jobs !== null &&
    spec.parallel_jobs !== undefined &&
    (!Number.isInteger(spec.parallel_jobs) || spec.parallel_jobs < 1 || spec.parallel_jobs > 64)
  ) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `parallel_jobs must be null or an integer in 1..=64 (got ${spec.parallel_jobs})`,
      field: 'parallel_jobs',
    });
  }
  if (!Array.isArray(spec.ligand_ids) || spec.ligand_ids.length === 0) {
    throw new KiteStudioError({
      code: KiteErrorCode.EmptyLigandLibrary,
      message: 'Select at least one ligand in the screening library before starting batch docking',
      field: 'ligand_ids',
    });
  }
  for (const id of spec.ligand_ids) {
    if (typeof id !== 'string' || !/^[A-Za-z0-9_.-]{1,96}$/.test(id.trim())) {
      throw new KiteStudioError({
        code: KiteErrorCode.LigandNotFound,
        message: `Invalid ligand_id "${id}"`,
        field: 'ligand_ids',
      });
    }
  }
  return spec;
}

/**
 * Normalize an optional declarative CampaignSpec payload into canonical Rust wire shape.
 * @param {Record<string, any>|null|undefined} raw
 */
export function normalizeCampaignSpec(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const groupsRaw = Array.isArray(raw.protein_groups)
    ? raw.protein_groups
    : Array.isArray(raw.proteinGroups)
      ? raw.proteinGroups
      : [];
  const protein_groups = [];
  const seenGroups = new Set();
  for (const g of groupsRaw) {
    if (!g || typeof g !== 'object') continue;
    const gid = String(g.group_id ?? g.groupId ?? g.id ?? '').trim();
    if (!gid || seenGroups.has(gid)) continue;
    seenGroups.add(gid);
    const name = String(g.name || gid).trim() || gid;
    const cidsRaw = Array.isArray(g.complex_ids)
      ? g.complex_ids
      : Array.isArray(g.complexIds)
        ? g.complexIds
        : [];
    const seenC = new Set();
    const complex_ids = [];
    for (const c of cidsRaw) {
      const cid = String(c ?? '').trim();
      if (cid && !seenC.has(cid.toUpperCase())) {
        seenC.add(cid.toUpperCase());
        complex_ids.push(cid);
      }
    }
    protein_groups.push({
      group_id: gid,
      name,
      complex_ids,
      ...(g.color_hex || g.colorHex ? { color_hex: String(g.color_hex || g.colorHex).trim() } : {}),
    });
  }

  const setsRaw = Array.isArray(raw.ligand_sets)
    ? raw.ligand_sets
    : Array.isArray(raw.ligandSets)
      ? raw.ligandSets
      : [];
  const ligand_sets = [];
  const seenSets = new Set();
  for (const s of setsRaw) {
    if (!s || typeof s !== 'object') continue;
    const sid = String(s.set_id ?? s.setId ?? s.id ?? '').trim();
    if (!sid || seenSets.has(sid)) continue;
    seenSets.add(sid);
    const name = String(s.name || sid).trim() || sid;
    const lidsRaw = Array.isArray(s.ligand_ids)
      ? s.ligand_ids
      : Array.isArray(s.ligandIds)
        ? s.ligandIds
        : [];
    const seenL = new Set();
    const ligand_ids = [];
    for (const l of lidsRaw) {
      const lid = String(l ?? '').trim();
      if (lid && !seenL.has(lid)) {
        seenL.add(lid);
        ligand_ids.push(lid);
      }
    }
    let origin = { kind: 'manual' };
    if (s.origin && typeof s.origin === 'object') {
      if (s.origin.kind === 'file' && s.origin.source_file) {
        origin = { kind: 'file', source_file: String(s.origin.source_file) };
      } else if (s.origin.kind === 'directory' && s.origin.dir_name) {
        origin = { kind: 'directory', dir_name: String(s.origin.dir_name) };
      }
    }
    ligand_sets.push({ set_id: sid, name, origin, ligand_ids });
  }

  const assignsRaw = Array.isArray(raw.assignments) ? raw.assignments : [];
  const assignments = [];
  for (const a of assignsRaw) {
    if (!a || typeof a !== 'object') continue;
    const sid = String(a.set_id ?? a.setId ?? '').trim();
    if (!sid) continue;
    const t = a.targets;
    let targets = { kind: 'all_targets' };
    if (t && typeof t === 'object') {
      if (t.kind === 'protein_group' && (t.group_id || t.groupId)) {
        targets = { kind: 'protein_group', group_id: String(t.group_id ?? t.groupId).trim() };
      } else if (t.kind === 'complex_ids' && Array.isArray(t.complex_ids ?? t.complexIds)) {
        const cids = (t.complex_ids ?? t.complexIds)
          .map((c) => String(c ?? '').trim())
          .filter(Boolean);
        targets = { kind: 'complex_ids', complex_ids: cids };
      } else if (t.kind === 'all_targets') {
        targets = { kind: 'all_targets' };
      }
    }
    assignments.push({ set_id: sid, targets });
  }

  const enforceApoRaw =
    raw.enforce_explicit_apo_box !== undefined
      ? raw.enforce_explicit_apo_box
      : raw.enforceExplicitApoBox;

  const outObj = raw.output ? normalizeCampaignOutputConfig(raw.output) : null;

  return {
    schema_version: Number(raw.schema_version ?? raw.schemaVersion ?? 1) || 1,
    campaign_id: String(raw.campaign_id ?? raw.campaignId ?? '').trim(),
    name: String(raw.name ?? '').trim(),
    protein_groups,
    ligand_sets,
    assignments,
    enforce_explicit_apo_box: enforceApoRaw !== undefined ? Boolean(enforceApoRaw) : true,
    ...(outObj ? { output: outObj } : {}),
  };
}

export const DEFAULT_CAMPAIGN_OUTPUT_CONFIG = Object.freeze({
  enabled: false,
  output_dir: '',
  folder_name: '',
  visual_top_k: 3,
  diagram_2d_theme: 'nature-mineral',
  top1_complexes_pdb: true,
  top1_ligands_sdf: true,
  all_poses_sdf: false,
  pocket_configs: true,
  matrix_tables: true,
  per_protein_tables: true,
  interactions_csv: true,
  html_report: true,
  campaign_manifest: true,
  diagrams_2d_svg: true,
  diagrams_2d_png: false,
  diagrams_2d_json: false,
  renders_3d_molstar_png: true,
  renders_3d_studio_png: false,
  export_glb: false,
  renders_3d_clay_surface: true,
  renders_3d_sss_preset: 'warm-beeswax',
  renders_3d_contact_labels: true,
  viewer_scripts: true,
  project_archive_kiteproj: false,
});

/**
 * Normalize a CampaignOutputConfig into the canonical Rust wire schema.
 * @param {Record<string, any> | null | undefined} raw
 */
export function normalizeCampaignOutputConfig(raw) {
  const src = raw && typeof raw === 'object' ? raw : {};
  const boolOr = (k, fallback) =>
    src[k] !== undefined ? Boolean(src[k]) : fallback;
  const topKNum = Number(src.visual_top_k ?? src.visualTopK ?? DEFAULT_CAMPAIGN_OUTPUT_CONFIG.visual_top_k);
  const visual_top_k = Number.isFinite(topKNum) && topKNum >= 0 ? Math.min(500, Math.trunc(topKNum)) : 3;
  return {
    enabled: boolOr('enabled', DEFAULT_CAMPAIGN_OUTPUT_CONFIG.enabled),
    output_dir: String(src.output_dir ?? src.outputDir ?? '').trim(),
    folder_name: String(src.folder_name ?? src.folderName ?? '').trim(),
    visual_top_k,
    diagram_2d_theme: String(
      src.diagram_2d_theme ?? src.diagram2dTheme ?? DEFAULT_CAMPAIGN_OUTPUT_CONFIG.diagram_2d_theme
    ).trim() || DEFAULT_CAMPAIGN_OUTPUT_CONFIG.diagram_2d_theme,
    top1_complexes_pdb: boolOr('top1_complexes_pdb', true),
    top1_ligands_sdf: boolOr('top1_ligands_sdf', true),
    all_poses_sdf: boolOr('all_poses_sdf', false),
    pocket_configs: boolOr('pocket_configs', true),
    matrix_tables: boolOr('matrix_tables', true),
    per_protein_tables: boolOr('per_protein_tables', true),
    interactions_csv: boolOr('interactions_csv', true),
    html_report: boolOr('html_report', true),
    campaign_manifest: boolOr('campaign_manifest', true),
    diagrams_2d_svg: boolOr('diagrams_2d_svg', true),
    diagrams_2d_png: boolOr('diagrams_2d_png', false),
    diagrams_2d_json: boolOr('diagrams_2d_json', false),
    renders_3d_molstar_png: boolOr('renders_3d_molstar_png', true),
    renders_3d_studio_png: boolOr('renders_3d_studio_png', false),
    export_glb: boolOr('export_glb', false),
    renders_3d_clay_surface: boolOr('renders_3d_clay_surface', true),
    renders_3d_sss_preset:
      typeof src.renders_3d_sss_preset === 'string' && src.renders_3d_sss_preset.trim()
        ? src.renders_3d_sss_preset.trim()
        : 'warm-beeswax',
    renders_3d_contact_labels: boolOr('renders_3d_contact_labels', true),
    viewer_scripts: boolOr('viewer_scripts', true),
    project_archive_kiteproj: boolOr('project_archive_kiteproj', false),
  };
}

/**
 * Normalize a MultiProteinBatchSpec (`M` receptors × `N` ligands) into the canonical Rust wire schema.
 * @param {Record<string, any>} [input]
 */
export function normalizeMultiProteinBatchSpec(input = {}) {
  const src = input && typeof input === 'object' ? input : {};
  const rawTargets = Array.isArray(src.targets)
    ? src.targets
    : Array.isArray(src.complex_ids)
      ? src.complex_ids
      : Array.isArray(src.complexIds)
        ? src.complexIds
        : [];
  const targets = [];
  const seenTargets = new Set();
  for (const raw of rawTargets) {
    const entry = typeof raw === 'string' ? { complex_id: raw } : raw && typeof raw === 'object' ? raw : null;
    if (!entry) continue;
    const cid = String(entry.complex_id ?? entry.complexId ?? '').trim();
    if (!cid || seenTargets.has(cid.toUpperCase())) continue;
    seenTargets.add(cid.toUpperCase());

    const rawMode = entry.box_mode ?? entry.boxMode ?? null;
    const boxMode =
      typeof rawMode === 'string' && rawMode.trim() ? rawMode.trim().toLowerCase() : null;
    const rawPad = entry.padding_angstrom ?? entry.paddingAngstrom;
    const paddingAngstrom =
      rawPad !== undefined && rawPad !== null && Number.isFinite(Number(rawPad))
        ? Number(rawPad)
        : null;

    let gridBox = null;
    const rawBox = entry.grid_box ?? entry.gridBox ?? null;
    if (rawBox && typeof rawBox === 'object' && Array.isArray(rawBox.center) && Array.isArray(rawBox.size)) {
      gridBox = {
        center: rawBox.center.slice(0, 3).map((v) => Number(v)),
        size: rawBox.size.slice(0, 3).map((v) => Number(v)),
        padding_angstrom: Number(rawBox.padding_angstrom ?? rawBox.paddingAngstrom ?? paddingAngstrom ?? 4.0),
      };
    }

    const prep =
      entry.prep && typeof entry.prep === 'object' ? normalizePrepConfig(entry.prep) : null;

    const rawTargetLigs = Array.isArray(entry.ligand_ids)
      ? entry.ligand_ids
      : Array.isArray(entry.ligandIds)
        ? entry.ligandIds
        : null;
    let targetLigandIds = null;
    if (Array.isArray(rawTargetLigs) && rawTargetLigs.length > 0) {
      const seenTargetLig = new Set();
      const cleaned = [];
      for (const raw of rawTargetLigs) {
        const lid = String(raw ?? '').trim();
        if (lid && !seenTargetLig.has(lid)) {
          seenTargetLig.add(lid);
          cleaned.push(lid);
        }
      }
      if (cleaned.length > 0) targetLigandIds = cleaned;
    }

    targets.push({
      complex_id: cid,
      grid_box: gridBox,
      box_mode: boxMode || (gridBox ? 'custom' : 'auto'),
      padding_angstrom: paddingAngstrom,
      prep,
      ...(targetLigandIds ? { ligand_ids: targetLigandIds } : {}),
    });
  }

  const base = normalizeDockingSpec({
    ...src,
    complex_id: targets[0]?.complex_id || src.complex_id || '2HYY',
  });
  const rawLigands = Array.isArray(src.ligand_ids)
    ? src.ligand_ids
    : Array.isArray(src.ligandIds)
      ? src.ligandIds
      : [];
  const ligandIds = [];
  const seenLig = new Set();
  for (const raw of rawLigands) {
    const id = String(raw ?? '').trim();
    if (id && !seenLig.has(id)) {
      seenLig.add(id);
      ligandIds.push(id);
    }
  }
  const rawParallel =
    src.parallel_jobs !== undefined ? src.parallel_jobs : src.parallelJobs;
  const parallelJobs =
    rawParallel === undefined || rawParallel === null || String(rawParallel).trim() === ''
      ? null
      : Number(rawParallel);
  const idempotencyKey = normalizeOptionalString(
    src.idempotency_key !== undefined ? src.idempotency_key : src.idempotencyKey
  );
  const campaign = normalizeCampaignSpec(src.campaign);

  return {
    targets,
    ligand_ids: ligandIds,
    pipeline: base.pipeline,
    num_modes: base.num_modes,
    export_all_poses: base.export_all_poses,
    parallel_jobs: parallelJobs,
    exhaustiveness: base.exhaustiveness,
    seed: base.seed,
    profile: base.profile,
    search: base.search,
    scoring: base.scoring,
    runtime: base.runtime,
    prep: base.prep,
    execution: base.execution,
    affinity: base.affinity,
    idempotency_key: idempotencyKey,
    ...(campaign ? { campaign } : {}),
  };
}

/**
 * Validate a MultiProteinBatchSpec against backend rules and throw KiteStudioError on violation.
 * @param {Record<string, any>} spec
 */
export function validateMultiProteinBatchSpecClient(spec) {
  if (!spec || typeof spec !== 'object') {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: 'Multi-protein batch specification must be an object',
    });
  }
  if (!Array.isArray(spec.targets) || spec.targets.length === 0) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: 'Select at least one target protein before starting multi-protein matrix docking',
      field: 'targets',
    });
  }
  if (spec.targets.length > 64) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `At most 64 target proteins are supported per multi-protein matrix run (got ${spec.targets.length})`,
      field: 'targets',
    });
  }
  const validModes = new Set(['auto', 'blind', 'custom']);
  for (let i = 0; i < spec.targets.length; i++) {
    const t = spec.targets[i];
    const cid = typeof t?.complex_id === 'string' ? t.complex_id.trim() : '';
    if (!cid || !/^[A-Za-z0-9_-]{1,64}$/.test(cid)) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidComplexId,
        message: `Invalid target complex_id "${t?.complex_id ?? ''}" at index ${i}`,
        field: 'targets',
      });
    }
    if (t.box_mode && !validModes.has(String(t.box_mode).toLowerCase())) {
      throw new KiteStudioError({
        code: KiteErrorCode.InvalidDockingConfig,
        message: `Unsupported box_mode "${t.box_mode}" for target "${cid}"`,
        field: 'targets',
      });
    }
    if (t.grid_box) {
      const gb = t.grid_box;
      if (
        !Array.isArray(gb.center) ||
        gb.center.length !== 3 ||
        gb.center.some((v) => typeof v !== 'number' || !Number.isFinite(v)) ||
        !Array.isArray(gb.size) ||
        gb.size.length !== 3 ||
        gb.size.some((v) => typeof v !== 'number' || !Number.isFinite(v) || v < 6.0 || v > 200.0)
      ) {
        throw new KiteStudioError({
          code: KiteErrorCode.InvalidGridBox,
          message: `Invalid grid_box for target "${cid}" (size axes must be within 6..200 Å)`,
          field: 'targets',
        });
      }
    }
    if (t.ligand_ids !== undefined && t.ligand_ids !== null) {
      if (!Array.isArray(t.ligand_ids)) {
        throw new KiteStudioError({
          code: KiteErrorCode.InvalidDockingConfig,
          message: `ligand_ids for target "${cid}" must be an array of ligand IDs`,
          field: 'targets',
        });
      }
      for (const lid of t.ligand_ids) {
        if (typeof lid !== 'string' || !/^[A-Za-z0-9_.-]{1,96}$/.test(lid.trim())) {
          throw new KiteStudioError({
            code: KiteErrorCode.LigandNotFound,
            message: `Invalid ligand_id "${lid}" for target "${cid}"`,
            field: 'targets',
          });
        }
      }
    }
  }

  validateDockingSpecClient({
    ...spec,
    complex_id: spec.targets[0].complex_id,
    grid_box: spec.targets[0].grid_box || {
      center: [0, 0, 0],
      size: [20, 20, 20],
      padding_angstrom: 4.0,
    },
  });

  if (
    spec.parallel_jobs !== null &&
    spec.parallel_jobs !== undefined &&
    (!Number.isInteger(spec.parallel_jobs) || spec.parallel_jobs < 1 || spec.parallel_jobs > 64)
  ) {
    throw new KiteStudioError({
      code: KiteErrorCode.InvalidDockingConfig,
      message: `parallel_jobs must be null or an integer in 1..=64 (got ${spec.parallel_jobs})`,
      field: 'parallel_jobs',
    });
  }
  const allTargetsHaveOwnLigands = spec.targets.every(
    (t) => Array.isArray(t.ligand_ids) && t.ligand_ids.length > 0
  );
  const hasCampaignAssignments = Boolean(
    spec.campaign &&
      Array.isArray(spec.campaign.assignments) &&
      spec.campaign.assignments.length > 0
  );
  const topLevelLigands = Array.isArray(spec.ligand_ids) ? spec.ligand_ids : [];
  if (topLevelLigands.length === 0 && !allTargetsHaveOwnLigands && !hasCampaignAssignments) {
    throw new KiteStudioError({
      code: KiteErrorCode.EmptyLigandLibrary,
      message: 'Select at least one ligand in the screening library before starting multi-protein matrix docking',
      field: 'ligand_ids',
    });
  }
  for (const id of topLevelLigands) {
    if (typeof id !== 'string' || !/^[A-Za-z0-9_.-]{1,96}$/.test(id.trim())) {
      throw new KiteStudioError({
        code: KiteErrorCode.LigandNotFound,
        message: `Invalid ligand_id "${id}"`,
        field: 'ligand_ids',
      });
    }
  }
  return spec;
}

/**
 * Normalize an MdAnalyzeRequest payload into canonical Rust wire shape.
 * @param {Record<string, any>} [input]
 */
export function normalizeMdAnalyzeRequest(input = {}) {
  const src = input && typeof input === 'object' ? input : {};
  const sessionId = String(src.session_id ?? src.sessionId ?? '').trim();
  const rawAlign = String(src.align_mode ?? src.alignMode ?? MdAlignMode.Ca)
    .trim()
    .toLowerCase();
  const alignMode = Object.values(MdAlignMode).includes(rawAlign) ? rawAlign : MdAlignMode.Ca;

  const refRaw = Number(src.reference_frame ?? src.referenceFrame ?? 0);
  const referenceFrame = Number.isFinite(refRaw) && refRaw >= 0 ? Math.floor(refRaw) : 0;

  const strideRaw = Number(src.stride ?? 1);
  const stride = Number.isFinite(strideRaw) && strideRaw >= 1 ? Math.floor(strideRaw) : 1;

  const startRaw = Number(src.start_frame ?? src.startFrame ?? 0);
  const startFrame = Number.isFinite(startRaw) && startRaw >= 0 ? Math.floor(startRaw) : 0;

  const endCandidate = src.end_frame !== undefined ? src.end_frame : src.endFrame;
  const endFrame =
    endCandidate !== null && endCandidate !== undefined && Number.isFinite(Number(endCandidate))
      ? Math.max(startFrame + 1, Math.floor(Number(endCandidate)))
      : null;

  const computeSasaRaw = src.compute_sasa !== undefined ? src.compute_sasa : src.computeSasa;
  const computeSasa = computeSasaRaw !== undefined ? Boolean(computeSasaRaw) : true;

  const sasaSamplesRaw = Number(src.sasa_max_samples ?? src.sasaMaxSamples ?? 80);
  const sasaMaxSamples = Number.isFinite(sasaSamplesRaw)
    ? Math.max(1, Math.min(500, Math.floor(sasaSamplesRaw)))
    : 80;

  const hbondRaw = Number(src.hbond_cutoff_angstrom ?? src.hbondCutoffAngstrom ?? 3.5);
  const hbondCutoff = Number.isFinite(hbondRaw)
    ? Math.max(2.0, Math.min(6.0, hbondRaw))
    : 3.5;

  const metalRaw = Number(src.metal_cutoff_angstrom ?? src.metalCutoffAngstrom ?? 2.8);
  const metalCutoff = Number.isFinite(metalRaw)
    ? Math.max(1.8, Math.min(4.5, metalRaw))
    : 2.8;

  return {
    session_id: sessionId,
    align_mode: alignMode,
    reference_frame: referenceFrame,
    stride,
    start_frame: startFrame,
    end_frame: endFrame,
    compute_sasa: computeSasa,
    sasa_max_samples: sasaMaxSamples,
    hbond_cutoff_angstrom: hbondCutoff,
    metal_cutoff_angstrom: metalCutoff,
  };
}
