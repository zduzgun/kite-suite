function normalizePositiveRunId(v) {
  return typeof v === 'number' && Number.isInteger(v) && v >= 1 ? v : null;
}

function buildInlineCandidatesFromBatchPoses(poses = []) {
  if (!Array.isArray(poses) || poses.length === 0) return [];
  const chosen = [];
  const seenPoseIds = new Set();
  const pushPose = (pose, label, role) => {
    if (!pose || !Array.isArray(pose.coords_centered) || pose.coords_centered.length === 0) return;
    if (seenPoseIds.has(pose.pose_id)) return;
    seenPoseIds.add(pose.pose_id);
    chosen.push({
      label,
      role,
      pose_id: pose.pose_id,
      centered_coords: pose.coords_centered,
      source_engine: pose.source_engine || null,
      cnn_rank: pose.cnn_rank ?? null,
      cnn_score: pose.cnn_score ?? null,
      affinity_rank: pose.boltz2_affinity?.affinity_rank ?? null,
      s_rank: pose.boltz2_affinity?.s_rank ?? null,
      est_pk: pose.boltz2_affinity?.est_pk ?? null,
      p_bind: pose.boltz2_affinity?.p_bind ?? null,
    });
  };
  const top1 = poses.find((p) => p.cnn_rank === 1) || poses[0];
  if (top1) {
    const hasCnn = top1.cnn_rank != null || top1.cnn_score != null;
    pushPose(
      top1,
      hasCnn ? `CNN #${top1.cnn_rank ?? 1} (Pose #${top1.pose_id})` : `Docked #1 (Pose #${top1.pose_id})`,
      hasCnn ? 'CNN Top-1' : 'Top-1'
    );
  }
  const anchor = poses.find((p) => /physical|anchor/i.test(String(p.hybrid_role || '')));
  if (anchor) pushPose(anchor, `Physical Anchor (Pose #${anchor.pose_id})`, 'Physical Anchor');
  const b2 = poses.find((p) => p.boltz2_affinity?.affinity_rank === 1);
  if (b2) pushPose(b2, `Boltz-2 #1 (Pose #${b2.pose_id})`, 'Boltz-2 #1');
  if (chosen.length === 1 && poses[1]) {
    pushPose(poses[1], `Pose #${poses[1].pose_id}`, poses[1].source_engine || 'Alternative');
  }
  return chosen;
}

/**
 * Orchestration controller for universal Boltz-2 GPU rescore, Stage B batch Top-N rescore,
 * and Comparative Pose & IFP Explorer requests.
 */
export function createAffinityController({
  bridge,
  getComplexId,
  getDockingConfig,
  getDockingResult,
  getBatchId,
  getActiveLigandId,
}) {
  async function runApexRescore(opts = {}, { onProgress } = {}) {
    const complexId = opts.complex_id ?? opts.complexId ?? getComplexId();
    const dockRes = getDockingResult?.();
    const cfg = getDockingConfig?.() || {};
    const posesFile = opts.poses_file ?? opts.posesFile ?? null;
    const ligandRef = opts.ligand_ref ?? opts.ligandRef ?? null;
    const hasExplicitPoses = Boolean(posesFile || ligandRef);
    const hasExplicitRunId = 'run_id' in opts || 'runId' in opts;
    const runId = hasExplicitPoses
      ? normalizePositiveRunId(hasExplicitRunId ? (opts.run_id ?? opts.runId) : null)
      : hasExplicitRunId
        ? normalizePositiveRunId(opts.run_id ?? opts.runId)
        : normalizePositiveRunId(dockRes?.run_id);
    const affinity = {
      ...(cfg.affinity || {}),
      ...(opts.affinity || {}),
      enabled: true,
    };
    const hasExplicitLig = 'ligand_id' in opts || 'ligandId' in opts;
    const ligandId = hasExplicitLig
      ? (opts.ligand_id ?? opts.ligandId ?? null)
      : hasExplicitPoses
        ? null
        : runId !== null
          ? (dockRes?.ligand_id ?? null)
          : (dockRes?.ligand_id ?? getActiveLigandId?.() ?? null);
    const req = {
      complex_id: complexId,
      run_id: runId,
      ligand_id: ligandId,
      poses_file: posesFile,
      ligand_ref: ligandRef,
      affinity,
      prep: opts.prep ?? cfg.prep,
      runtime: opts.runtime ?? cfg.runtime,
      kite_bin_path: opts.kite_bin_path ?? opts.kiteBinPath ?? cfg.execution?.kite_bin_path ?? null,
    };
    return await bridge.runApexRescore(req, { onProgress });
  }

  async function runBatchRescoreTop(opts = {}, { onProgress } = {}) {
    const batchId = opts.batch_id ?? opts.batchId ?? getBatchId?.();
    if (!batchId) {
      throw new Error('No active batch screening report available for Stage B GPU rescoring.');
    }
    const cfg = getDockingConfig?.() || {};
    const topN = Number(opts.top_n_ligands ?? opts.topNLigands ?? 10);
    const req = {
      batch_id: batchId,
      top_n_ligands: Number.isFinite(topN) && topN >= 1 ? Math.trunc(topN) : 10,
      affinity: {
        ...(cfg.affinity || {}),
        ...(opts.affinity || {}),
        enabled: true,
      },
      kite_bin_path: opts.kite_bin_path ?? opts.kiteBinPath ?? cfg.execution?.kite_bin_path ?? null,
    };
    return await bridge.runBatchRescoreTop(req, { onProgress });
  }

  async function comparePoses(opts = {}) {
    const complexId = opts.complex_id ?? opts.complexId ?? getComplexId();
    const dockRes = getDockingResult?.();
    const hasExplicitRunId = 'run_id' in opts || 'runId' in opts;
    const runId = hasExplicitRunId
      ? normalizePositiveRunId(opts.run_id ?? opts.runId)
      : normalizePositiveRunId(dockRes?.run_id);
    const hasExplicitLig = 'ligand_id' in opts || 'ligandId' in opts;
    const ligandId = hasExplicitLig
      ? (opts.ligand_id ?? opts.ligandId ?? null)
      : runId !== null
        ? (dockRes?.ligand_id ?? null)
        : (dockRes?.ligand_id ?? getActiveLigandId?.() ?? null);
    const candidates = Array.isArray(opts.candidates)
      ? opts.candidates
      : runId === null && Array.isArray(dockRes?.poses) && dockRes.poses.length > 0
        ? buildInlineCandidatesFromBatchPoses(dockRes.poses)
        : [];
    const req = {
      complex_id: complexId,
      run_id: runId,
      ligand_id: ligandId,
      candidates,
    };
    return await bridge.comparePoses(req);
  }

  async function runUniversalScoreBatch(opts = {}, { onProgress } = {}) {
    const complexId = opts.complex_id ?? opts.complexId ?? getComplexId();
    const cfg = getDockingConfig?.() || {};
    const items = Array.isArray(opts.items) ? opts.items : [];
    const req = {
      complex_id: complexId,
      items,
      affinity: {
        ...(cfg.affinity || {}),
        ...(opts.affinity || {}),
        enabled: true,
      },
      prep: opts.prep ?? cfg.prep,
      kite_bin_path: opts.kite_bin_path ?? opts.kiteBinPath ?? cfg.execution?.kite_bin_path ?? null,
      runtime: opts.runtime ?? cfg.runtime ?? null,
    };
    return await bridge.runUniversalScoreBatch(req, { onProgress });
  }

  async function runApexSupport(opts = {}, { onProgress } = {}) {
    const complexId = opts.complex_id ?? opts.complexId ?? getComplexId();
    const cfg = getDockingConfig?.() || {};
    const req = {
      complex_id: complexId,
      ligand_id: opts.ligand_id ?? opts.ligandId ?? cfg.ligand_id ?? null,
      grid_box: opts.grid_box ?? opts.gridBox ?? cfg.grid_box,
      seed: opts.seed ?? cfg.affinity?.affinity_seed ?? 20261201,
      weights_path: opts.weights_path ?? opts.weightsPath ?? cfg.affinity?.weights_path ?? null,
      rescore_with_affinity: opts.rescore_with_affinity ?? true,
      affinity: {
        ...(cfg.affinity || {}),
        ...(opts.affinity || {}),
        enabled: Boolean(opts.rescore_with_affinity ?? true),
      },
      prep: opts.prep ?? cfg.prep,
      kite_bin_path: opts.kite_bin_path ?? opts.kiteBinPath ?? cfg.execution?.kite_bin_path ?? null,
      runtime: opts.runtime ?? cfg.runtime ?? null,
    };
    return await bridge.runApexSupport(req, { onProgress });
  }

  async function runExternalDockerAffinity(opts = {}, { onProgress } = {}) {
    const complexId = opts.complex_id ?? opts.complexId ?? getComplexId();
    const cfg = getDockingConfig?.() || {};
    const req = {
      complex_id: complexId,
      ligand_id: opts.ligand_id ?? opts.ligandId ?? cfg.ligand_id ?? null,
      grid_box: opts.grid_box ?? opts.gridBox ?? cfg.grid_box,
      driver: opts.driver || 'vina',
      custom_template: opts.custom_template ?? null,
      docker_bin_path: opts.docker_bin_path ?? null,
      extra_docker_args: Array.isArray(opts.extra_docker_args) ? opts.extra_docker_args : [],
      affinity: {
        ...(cfg.affinity || {}),
        ...(opts.affinity || {}),
        enabled: true,
      },
      prep: opts.prep ?? cfg.prep,
      kite_bin_path: opts.kite_bin_path ?? opts.kiteBinPath ?? cfg.execution?.kite_bin_path ?? null,
      runtime: opts.runtime ?? cfg.runtime ?? null,
    };
    return await bridge.runExternalDockerAffinity(req, { onProgress });
  }

  async function evaluateAffinityBenchmark(opts = {}) {
    const req = {
      batch_id: opts.batch_id ?? getBatchId?.() ?? null,
      run_ids: Array.isArray(opts.run_ids) ? opts.run_ids : [],
      experimental_csv: opts.experimental_csv ?? null,
      experimental_sdf: opts.experimental_sdf ?? null,
      experimental_entries: Array.isArray(opts.experimental_entries) ? opts.experimental_entries : [],
      default_unit: opts.default_unit || 'pk',
      active_cutoff_pk: Number.isFinite(Number(opts.active_cutoff_pk))
        ? Number(opts.active_cutoff_pk)
        : 7.0,
    };
    return await bridge.evaluateAffinityBenchmark(req);
  }

  return {
    runApexRescore,
    runBatchRescoreTop,
    comparePoses,
    runUniversalScoreBatch,
    runApexSupport,
    runExternalDockerAffinity,
    evaluateAffinityBenchmark,
  };
}
