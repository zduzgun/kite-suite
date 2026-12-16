//! KITE Apex CLI docking coordinator (routes 100% of docking, rescoring, and diagnostics to external `kite`).

pub mod affinity_stats;
pub mod batch;
pub mod commands;
pub mod discovery;
pub mod external;
pub(crate) mod parse;
pub mod prep;
pub mod vina;
pub(crate) mod writers;

use kite_proto::{
    AffinityConfig, AffinityMsaMode, ApexPipeline, DockingJobResult, DockingJobSpec,
    ExecutionProfile, FlexibleSideChainMode, KiteProfile,
};

use crate::{validate_complex_id, CoreError, ParsedComplex, StudioCore};

/// Validates [`AffinityConfig`] shared across single docking, batch rescoring, and Tab 5 Affinity tools.
pub(crate) fn validate_affinity_config(cfg: &AffinityConfig) -> Result<(), CoreError> {
    if let Some(n) = cfg.top_n_ligands {
        if n == 0 || n > 10_000 {
            return Err(CoreError::InvalidDockingConfig {
                field: "affinity.top_n_ligands".to_string(),
                reason: format!(
                    "affinity.top_n_ligands must be in 1..=10000 (or null for all), got {n}"
                ),
            });
        }
    }
    if let Some(k) = cfg.top_k {
        if k == 0 || k > 500 {
            return Err(CoreError::InvalidDockingConfig {
                field: "affinity.top_k".to_string(),
                reason: format!("affinity.top_k must be in 1..=500 (or null for all), got {k}"),
            });
        }
    }
    if let Some(m) = cfg.max_msa_seqs {
        if m == 0 || m > 16_384 {
            return Err(CoreError::InvalidDockingConfig {
                field: "affinity.max_msa_seqs".to_string(),
                reason: format!("affinity.max_msa_seqs must be in 1..=16384, got {m}"),
            });
        }
    }
    if let Some(ref resname) = cfg.ligand_resname {
        let trimmed = resname.trim();
        if !trimmed.is_empty()
            && (trimmed.len() > 4 || !trimmed.bytes().all(|b| b.is_ascii_alphanumeric()))
        {
            return Err(CoreError::InvalidDockingConfig {
                field: "affinity.ligand_resname".to_string(),
                reason: format!(
                    "affinity.ligand_resname must be 1..=4 ASCII alphanumeric characters, got '{trimmed}'"
                ),
            });
        }
    }
    if cfg.weights_path.as_deref().is_some_and(|s| s.contains('\0')) {
        return Err(CoreError::InvalidDockingConfig {
            field: "affinity.weights_path".to_string(),
            reason: "affinity.weights_path must not contain NUL bytes".to_string(),
        });
    }
    if cfg.msa_cache_dir.as_deref().is_some_and(|s| s.contains('\0')) {
        return Err(CoreError::InvalidDockingConfig {
            field: "affinity.msa_cache_dir".to_string(),
            reason: "affinity.msa_cache_dir must not contain NUL bytes".to_string(),
        });
    }
    if cfg.enabled
        && cfg.msa_mode == AffinityMsaMode::LocalA3m
        && cfg.msa_files.is_empty()
        && cfg.msa_paths.is_empty()
    {
        return Err(CoreError::InvalidDockingConfig {
            field: "affinity.msa_mode".to_string(),
            reason: "local_a3m MSA mode requires at least one `.a3m` / `.a3m.gz` file or path"
                .to_string(),
        });
    }
    Ok(())
}

/// Validates `DockingJobSpec` bounds and residue syntax without silent clamping.
pub fn validate_docking_spec(
    spec: &DockingJobSpec,
    complex: &ParsedComplex,
) -> Result<(), CoreError> {
    if spec.execution.profile == ExecutionProfile::BuiltinApex {
        return Err(CoreError::InvalidDockingConfig {
            field: "execution.profile".to_string(),
            reason: "built-in docking engine has been removed; KITE Studio invokes the external `kite` CLI exclusively".to_string(),
        });
    }
    if spec.profile == KiteProfile::Custom {
        return Err(CoreError::InvalidDockingConfig {
            field: "profile".to_string(),
            reason: "real KITE Apex supports named profiles: hop, cruise, soar, apex, apex+".to_string(),
        });
    }
    if spec.profile == KiteProfile::ApexPlus && spec.pipeline != ApexPipeline::Dock {
        return Err(CoreError::InvalidDockingConfig {
            field: "profile".to_string(),
            reason: "Apex+ (5 engines + Boltz-2 RePaint diffusion) is only available on the external KITE Apex pipeline".to_string(),
        });
    }
    if let Some(ref aff) = spec.affinity {
        if aff.enabled {
            validate_affinity_config(aff)?;
        }
    }

    if !spec.grid_box.center.iter().all(|v| v.is_finite())
        || !spec
            .grid_box
            .size
            .iter()
            .all(|v| v.is_finite() && *v > 0.0 && *v <= 200.0)
        || !spec.grid_box.padding_angstrom.is_finite()
        || spec.grid_box.padding_angstrom < 0.0
        || spec.grid_box.padding_angstrom > 40.0
    {
        return Err(CoreError::InvalidGridBox(format!(
            "grid_box center {:?}, size {:?} (must be in (0, 200]), and padding_angstrom {} (must be in [0, 40]) must be valid",
            spec.grid_box.center, spec.grid_box.size, spec.grid_box.padding_angstrom
        )));
    }

    if !spec.export_all_poses && !(1..=500).contains(&spec.num_modes) {
        return Err(CoreError::InvalidDockingConfig {
            field: "num_modes".to_string(),
            reason: format!(
                "num_modes must be in 1..=500 when export_all_poses is false, got {}",
                spec.num_modes
            ),
        });
    }
    if !(1..=64).contains(&spec.exhaustiveness) {
        return Err(CoreError::InvalidDockingConfig {
            field: "exhaustiveness".to_string(),
            reason: format!(
                "exhaustiveness must be in 1..=64, got {}",
                spec.exhaustiveness
            ),
        });
    }
    if !(1..=100).contains(&spec.runtime.resources_pct) {
        return Err(CoreError::InvalidDockingConfig {
            field: "runtime.resources_pct".to_string(),
            reason: format!(
                "runtime.resources_pct must be in 1..=100, got {}",
                spec.runtime.resources_pct
            ),
        });
    }
    if spec.prep.flexible_side_chains.max_residues > 12 {
        return Err(CoreError::InvalidDockingConfig {
            field: "prep.flexible_side_chains.max_residues".to_string(),
            reason: format!(
                "max_residues must be in 0..=12, got {}",
                spec.prep.flexible_side_chains.max_residues
            ),
        });
    }
    if spec.prep.flexible_side_chains.mode == FlexibleSideChainMode::ExplicitResidues {
        let res_list = &spec.prep.flexible_side_chains.residues;
        if res_list.is_empty() || res_list.len() > 12 {
            return Err(CoreError::InvalidDockingConfig {
                field: "prep.flexible_side_chains.residues".to_string(),
                reason: format!(
                    "explicit flexible residues must contain 1..=12 entries, got {}",
                    res_list.len()
                ),
            });
        }
        for entry in res_list {
            let trimmed = entry.trim();
            let Some((chain_part, seq_part)) = trimmed.split_once(':') else {
                return Err(CoreError::InvalidDockingConfig {
                    field: "prep.flexible_side_chains.residues".to_string(),
                    reason: format!("invalid residue specifier {trimmed:?}; expected CHAIN:RESSEQ"),
                });
            };
            let chain = chain_part.trim();
            let Ok(res_seq) = seq_part.trim().parse::<i32>() else {
                return Err(CoreError::InvalidDockingConfig {
                    field: "prep.flexible_side_chains.residues".to_string(),
                    reason: format!("invalid residue sequence number in {trimmed:?}"),
                });
            };
            if chain.is_empty() {
                return Err(CoreError::InvalidDockingConfig {
                    field: "prep.flexible_side_chains.residues".to_string(),
                    reason: format!("empty chain ID in {trimmed:?}"),
                });
            }
            let found = complex
                .protein_atoms
                .iter()
                .any(|a| a.id.chain == chain && a.id.res_seq == res_seq);
            if !found {
                return Err(CoreError::InvalidDockingConfig {
                    field: "prep.flexible_side_chains.residues".to_string(),
                    reason: format!("residue {chain}:{res_seq} does not exist in receptor"),
                });
            }
        }
    }
    if !(1..=7200).contains(&spec.execution.timeout_secs) {
        return Err(CoreError::InvalidDockingConfig {
            field: "execution.timeout_secs".to_string(),
            reason: format!(
                "execution.timeout_secs must be in 1..=7200, got {}",
                spec.execution.timeout_secs
            ),
        });
    }

    Ok(())
}

/// Validates and runs a docking job through the external `kite` CLI binary.
pub fn run_docking_job_impl(
    core: &StudioCore,
    spec: DockingJobSpec,
) -> Result<DockingJobResult, CoreError> {
    run_docking_job_with_progress_impl(core, spec, |_| {})
}

/// Validates and runs a docking job while forwarding live external CLI progress events.
pub fn run_docking_job_with_progress_impl<F>(
    core: &StudioCore,
    spec: DockingJobSpec,
    on_progress: F,
) -> Result<DockingJobResult, CoreError>
where
    F: FnMut(kite_proto::DockingProgressEvent),
{
    validate_complex_id(&spec.complex_id)?;
    let bundle = core.load_receptor_bundle(&spec.complex_id)?;
    validate_docking_spec(&spec, &bundle.complex)?;
    match spec.pipeline {
        ApexPipeline::AutoDockVina => {
            if let Some(aff) = spec.affinity.as_ref().filter(|a| a.enabled) {
                let _ = external::resolve_affinity_binary(None, core.bundled_bin_dir())?;
                let mut res = vina::run_vina_docking_with_progress(core, &spec, on_progress)?;
                commands::rescore::rescore_docking_job_result(
                    core,
                    &mut res,
                    aff,
                    None,
                    &spec.prep,
                )?;
                Ok(res)
            } else {
                vina::run_vina_docking_with_progress(core, &spec, on_progress)
            }
        }
        ApexPipeline::Dock | ApexPipeline::DockNative | ApexPipeline::GninaOriginal => {
            external::run_docking_job_external_with_progress(core, &spec, on_progress)
        }
    }
}
