//! Deterministic pure-Rust experimental activity parser and affinity benchmarking statistics
//! (Spearman rho with average tie ranks, Pearson r, Kendall tau-b, RMSE, MAE, ROC-AUC, EF1/5/10%).

use std::collections::{BTreeMap, HashMap};

use kite_proto::{
    AffinityMethodStats, AffinityValidationPoint, AffinityValidationReport,
    AffinityValidationRequest, BatchDockingReport, BatchItemStatus, DockingJobResult,
    ExperimentalActivityUnit, ExperimentalAffinityEntry,
};

use crate::{CoreError, StudioCore};

const RT_LN10_298K: f64 = 0.00198720425864083 * 298.15 * std::f64::consts::LN_10;

/// Converts an experimental potency value in `unit` to dimensionless pK (`-log10(Kd/M)`).
pub fn convert_to_pk(raw_value: f64, unit: ExperimentalActivityUnit) -> Result<f64, CoreError> {
    if !raw_value.is_finite() {
        return Err(CoreError::InvalidDockingConfig {
            field: "experimental_value".to_string(),
            reason: "experimental activity value must be finite".to_string(),
        });
    }
    match unit {
        ExperimentalActivityUnit::Pk => Ok(raw_value),
        ExperimentalActivityUnit::KiNm
        | ExperimentalActivityUnit::KdNm
        | ExperimentalActivityUnit::Ic50Nm => {
            if raw_value <= 0.0 {
                return Err(CoreError::InvalidDockingConfig {
                    field: "experimental_value".to_string(),
                    reason: format!("nM concentration must be > 0, got {raw_value}"),
                });
            }
            Ok(9.0 - raw_value.log10())
        }
        ExperimentalActivityUnit::KiUm
        | ExperimentalActivityUnit::KdUm
        | ExperimentalActivityUnit::Ic50Um => {
            if raw_value <= 0.0 {
                return Err(CoreError::InvalidDockingConfig {
                    field: "experimental_value".to_string(),
                    reason: format!("uM concentration must be > 0, got {raw_value}"),
                });
            }
            Ok(6.0 - raw_value.log10())
        }
        ExperimentalActivityUnit::DeltaGKcalMol => Ok(-raw_value / RT_LN10_298K),
    }
}

fn canonical_compound_key(raw: &str) -> String {
    let mut s = raw.trim().trim_matches('"').trim_matches('\'').to_string();
    let low = s.to_ascii_lowercase();
    for ext in [".sdf", ".mol2", ".pdbqt", ".pdb"] {
        if low.ends_with(ext) && s.len() > ext.len() {
            s.truncate(s.len() - ext.len());
            break;
        }
    }
    let low2 = s.to_ascii_lowercase();
    for suf in ["_poses", "-poses", "_out", "-out", "_pose1"] {
        if low2.ends_with(suf) && s.len() > suf.len() {
            s.truncate(s.len() - suf.len());
            break;
        }
    }
    s.trim().to_ascii_lowercase()
}

fn infer_unit_from_label(label: &str, fallback: ExperimentalActivityUnit) -> ExperimentalActivityUnit {
    let l = label
        .trim()
        .to_ascii_lowercase()
        .replace([' ', '-', '_'], "");
    if l.contains("kinm") {
        ExperimentalActivityUnit::KiNm
    } else if l.contains("kdnm") {
        ExperimentalActivityUnit::KdNm
    } else if l.contains("ic50nm") || l.contains("ec50nm") {
        ExperimentalActivityUnit::Ic50Nm
    } else if l.contains("kium") {
        ExperimentalActivityUnit::KiUm
    } else if l.contains("kdum") {
        ExperimentalActivityUnit::KdUm
    } else if l.contains("ic50um") || l.contains("ec50um") {
        ExperimentalActivityUnit::Ic50Um
    } else if l.contains("deltag") || l.contains("dgexp") || l.contains("kcal") {
        ExperimentalActivityUnit::DeltaGKcalMol
    } else if l.contains("pki")
        || l.contains("pkd")
        || l.contains("pic50")
        || l.contains("pec50")
        || l.contains("pchembl")
        || l.contains("exppk")
        || l.contains("experimentalpk")
        || l == "pk"
    {
        ExperimentalActivityUnit::Pk
    } else {
        fallback
    }
}

fn unit_from_units_cell(
    units_cell: &str,
    col_header: &str,
    fallback: ExperimentalActivityUnit,
) -> ExperimentalActivityUnit {
    let u = units_cell.trim().to_ascii_lowercase();
    match u.as_str() {
        "nm" => ExperimentalActivityUnit::Ic50Nm,
        "um" | "µm" | "μm" => ExperimentalActivityUnit::Ic50Um,
        "kcal/mol" | "kcal mol-1" => ExperimentalActivityUnit::DeltaGKcalMol,
        "pk" | "pki" | "pkd" | "pic50" | "pchembl" => ExperimentalActivityUnit::Pk,
        _ => infer_unit_from_label(col_header, fallback),
    }
}

fn split_delimited_line(line: &str, delim: char) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                cur.push('"');
                let _ = chars.next();
            } else {
                in_quotes = !in_quotes;
            }
        } else if c == delim && !in_quotes {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

fn detect_delimiter(sample_line: &str) -> char {
    let commas = sample_line.matches(',').count();
    let tabs = sample_line.matches('\t').count();
    let semis = sample_line.matches(';').count();
    if tabs >= commas && tabs >= semis && tabs > 0 {
        '\t'
    } else if semis > commas && semis > 0 {
        ';'
    } else {
        ','
    }
}

/// Parses CSV/TSV experimental bioactivities into canonical `(compound_id, pk)` records.
pub fn parse_experimental_csv(
    csv_text: &str,
    default_unit: ExperimentalActivityUnit,
) -> Result<Vec<(String, f64)>, CoreError> {
    let cleaned = csv_text.trim_start_matches('\u{feff}');
    let lines: Vec<&str> = cleaned
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if lines.is_empty() {
        return Ok(Vec::new());
    }
    let delim = detect_delimiter(lines[0]);
    let first_cells = split_delimited_line(lines[0], delim);
    if first_cells.len() < 2 {
        return Err(CoreError::InvalidDockingConfig {
            field: "experimental_csv".to_string(),
            reason: "experimental CSV/TSV must have at least 2 columns (compound_id, activity)"
                .to_string(),
        });
    }

    let first_val_is_num = first_cells[1].parse::<f64>().is_ok();
    let (start_idx, id_col, val_col, unit_col, header_val_name) = if !first_val_is_num {
        let norm_headers: Vec<String> = first_cells
            .iter()
            .map(|h| {
                h.trim()
                    .to_ascii_lowercase()
                    .replace([' ', '-', '_'], "")
            })
            .collect();
        let id_candidates = [
            "compoundid",
            "ligandid",
            "ligandname",
            "moleculechemblid",
            "chemblid",
            "molid",
            "caseid",
            "case",
            "ligand",
            "compound",
            "name",
            "title",
            "id",
        ];
        let val_candidates = [
            "experimentalpk",
            "exppk",
            "pki",
            "pkd",
            "pic50",
            "pec50",
            "pchemblvalue",
            "pchembl",
            "affinitypk",
            "pk",
            "kinm",
            "kdnm",
            "ic50nm",
            "kium",
            "kdum",
            "ic50um",
            "dgexp",
            "deltag",
            "standardvalue",
            "activity",
            "value",
        ];
        let id_idx = id_candidates
            .iter()
            .find_map(|cand| norm_headers.iter().position(|h| h == cand))
            .unwrap_or(0);
        let val_idx = val_candidates
            .iter()
            .find_map(|cand| {
                norm_headers
                    .iter()
                    .position(|h| h == cand && norm_headers[id_idx] != *cand)
            })
            .or_else(|| (1..norm_headers.len()).find(|&i| i != id_idx))
            .unwrap_or(1);
        let unit_idx = norm_headers
            .iter()
            .position(|h| h == "standardunits" || h == "unit" || h == "units");
        let hdr_name = first_cells.get(val_idx).cloned().unwrap_or_default();
        (1usize, id_idx, val_idx, unit_idx, hdr_name)
    } else {
        (0usize, 0usize, 1usize, None, String::new())
    };

    let mut out = Vec::new();
    for line in lines.iter().skip(start_idx) {
        let cells = split_delimited_line(line, delim);
        let Some(cid) = cells.get(id_col).map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(raw_s) = cells.get(val_col).map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            continue;
        };
        let Ok(raw_val) = raw_s.parse::<f64>() else {
            continue;
        };
        let unit = match unit_col.and_then(|ui| cells.get(ui)) {
            Some(u_str) if !u_str.trim().is_empty() => {
                unit_from_units_cell(u_str, &header_val_name, default_unit)
            }
            _ => infer_unit_from_label(&header_val_name, default_unit),
        };
        let pk = convert_to_pk(raw_val, unit)?;
        out.push((cid.to_string(), pk));
    }
    Ok(out)
}

/// Parses experimental assay tags embedded in an SDF library (`> <experimental_pK>`, `> <pKi>`, etc.).
pub fn parse_experimental_sdf(
    sdf_text: &str,
    default_unit: ExperimentalActivityUnit,
) -> Result<Vec<(String, f64)>, CoreError> {
    let mut out = Vec::new();
    let tag_priority = [
        "experimentalpk",
        "exppk",
        "pki",
        "pkd",
        "pic50",
        "pec50",
        "pchembl",
        "pchemblvalue",
        "pk",
        "kinm",
        "kdnm",
        "ic50nm",
        "kium",
        "kdum",
        "ic50um",
        "dgexp",
        "deltag",
    ];
    let id_tags = [
        "compoundid",
        "ligandid",
        "moleculechemblid",
        "chemblid",
        "id",
        "name",
        "title",
    ];

    for (rec_idx, block) in sdf_text.split("$$$$").enumerate() {
        let trimmed = block.trim();
        if trimmed.is_empty() {
            continue;
        }
        let first_line = trimmed
            .lines()
            .next()
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        let mut props: Vec<(String, String)> = Vec::new();
        let lines: Vec<&str> = trimmed.lines().collect();
        let mut i = 0;
        while i < lines.len() {
            let l = lines[i].trim();
            if let Some(s) = l.find('<') {
                if l.starts_with('>') {
                    if let Some(e) = l[s + 1..].find('>') {
                        let tag_name = l[s + 1..s + 1 + e].trim().to_string();
                        let mut val_lines = Vec::new();
                        i += 1;
                        while i < lines.len() && !lines[i].trim().is_empty() && !lines[i].trim_start().starts_with('>') {
                            val_lines.push(lines[i].trim());
                            i += 1;
                        }
                        if !val_lines.is_empty() {
                            props.push((tag_name, val_lines.join(" ")));
                        }
                        continue;
                    }
                }
            }
            i += 1;
        }

        let norm = |s: &str| s.trim().to_ascii_lowercase().replace([' ', '-', '_'], "");
        let compound_id = id_tags
            .iter()
            .find_map(|t| {
                props
                    .iter()
                    .find(|(k, v)| norm(k) == *t && !v.trim().is_empty())
                    .map(|(_, v)| v.trim().to_string())
            })
            .filter(|s| !s.is_empty())
            .or_else(|| (!first_line.is_empty()).then_some(first_line))
            .unwrap_or_else(|| format!("ligand_{}", rec_idx + 1));

        let mut matched_pk: Option<f64> = None;
        for cand_tag in tag_priority {
            if let Some((raw_tag, raw_val_str)) = props.iter().find(|(k, _)| norm(k) == cand_tag) {
                if let Ok(raw_val) = raw_val_str.trim().parse::<f64>() {
                    let unit = infer_unit_from_label(raw_tag, default_unit);
                    matched_pk = Some(convert_to_pk(raw_val, unit)?);
                    break;
                }
            }
        }
        if let Some(pk) = matched_pk {
            out.push((compound_id, pk));
        }
    }
    Ok(out)
}

type ExperimentalLookupResult = (BTreeMap<String, (String, f64)>, usize, usize, Vec<String>);

fn collect_experimental_map(
    req: &AffinityValidationRequest,
) -> Result<ExperimentalLookupResult, CoreError> {
    let mut rows: Vec<(String, f64)> = Vec::new();
    if let Some(ref csv) = req.experimental_csv {
        if !csv.trim().is_empty() {
            rows.extend(parse_experimental_csv(csv, req.default_unit)?);
        }
    }
    if let Some(ref sdf) = req.experimental_sdf {
        if !sdf.trim().is_empty() {
            rows.extend(parse_experimental_sdf(sdf, req.default_unit)?);
        }
    }
    for entry in &req.experimental_entries {
        let ExperimentalAffinityEntry {
            compound_id,
            raw_value,
            unit,
        } = entry;
        if compound_id.trim().is_empty() {
            continue;
        }
        let pk = convert_to_pk(*raw_value, *unit)?;
        rows.push((compound_id.trim().to_string(), pk));
    }

    let total_raw = rows.len();
    let mut grouped: BTreeMap<String, (String, Vec<f64>)> = BTreeMap::new();
    for (id, pk) in rows {
        let key = canonical_compound_key(&id);
        if !key.is_empty() {
            grouped
                .entry(key)
                .and_modify(|(_, vals)| vals.push(pk))
                .or_insert_with(|| (id, vec![pk]));
        }
    }

    let mut map = BTreeMap::new();
    let mut dup_count = 0usize;
    let mut dup_ids = Vec::new();
    for (key, (id, vals)) in grouped {
        if vals.len() > 1 {
            dup_count += vals.len() - 1;
            dup_ids.push(id.clone());
        }
        let mean_pk = vals.iter().sum::<f64>() / (vals.len() as f64);
        map.insert(key, (id, mean_pk));
    }
    Ok((map, total_raw, dup_count, dup_ids))
}

#[derive(Clone)]
struct PredictionCandidate {
    compound_id: String,
    ligand_id: Option<String>,
    run_id: Option<u32>,
    pose_id: Option<u32>,
    hybrid_pk: Option<f64>,
    hybrid_s_rank: Option<f64>,
    boltz2_top1_pk: Option<f64>,
    boltz2_s_rank: Option<f64>,
    binder_probability: Option<f64>,
    cnn_affinity_pk: Option<f64>,
    cnn_score: Option<f64>,
    native_score_kcal: Option<f64>,
    head1: Option<f64>,
    head2: Option<f64>,
    prob1: Option<f64>,
    prob2: Option<f64>,
    rmsd_to_anchor_a: Option<f64>,
    decoy_inflation_suppressed: Option<f64>,
    distant_rescue_credit: Option<f64>,
    source_engine: Option<String>,
    msa_source: Option<String>,
    n_msa: Option<u32>,
}

fn candidate_from_batch(report: &BatchDockingReport) -> Vec<PredictionCandidate> {
    report
        .results
        .iter()
        .filter(|r| r.status == BatchItemStatus::Completed)
        .map(|row| {
            let best_aff_pose = row
                .poses
                .iter()
                .filter_map(|p| p.boltz2_affinity.as_ref().map(|a| (p, a)))
                .min_by_key(|(_, a)| a.affinity_rank);
            let top_pose = best_aff_pose
                .map(|(p, _)| p)
                .or_else(|| row.poses.first());

            let boltz2_top1_pk = best_aff_pose.map(|(_, a)| f64::from(a.est_pk));
            let boltz2_s_rank = row
                .boltz2_best_s_rank
                .map(f64::from)
                .or_else(|| best_aff_pose.map(|(_, a)| f64::from(a.s_rank)));
            let binder_probability = row
                .boltz2_best_p_bind
                .map(f64::from)
                .or_else(|| best_aff_pose.map(|(_, a)| f64::from(a.p_bind)));

            PredictionCandidate {
                compound_id: if !row.ligand_name.trim().is_empty() {
                    row.ligand_name.clone()
                } else {
                    row.ligand_id.clone()
                },
                ligand_id: Some(row.ligand_id.clone()),
                run_id: None,
                pose_id: top_pose.map(|p| p.pose_id),
                hybrid_pk: row.boltz2_hybrid_pk.map(f64::from).or(boltz2_top1_pk),
                hybrid_s_rank: row.boltz2_hybrid_s_rank.map(f64::from).or(boltz2_s_rank),
                boltz2_top1_pk,
                boltz2_s_rank,
                binder_probability,
                cnn_affinity_pk: row
                    .best_cnn_affinity_pk
                    .map(f64::from)
                    .or_else(|| top_pose.and_then(|p| p.cnn_affinity_pk.map(f64::from))),
                cnn_score: row
                    .best_cnn_score
                    .map(f64::from)
                    .or_else(|| top_pose.and_then(|p| p.cnn_score.map(f64::from))),
                native_score_kcal: row
                    .best_native_score
                    .or(row.best_affinity_kcal)
                    .map(f64::from)
                    .or_else(|| top_pose.and_then(|p| p.native_score.map(f64::from))),
                head1: best_aff_pose.and_then(|(_, a)| a.head1.map(f64::from)),
                head2: best_aff_pose.and_then(|(_, a)| a.head2.map(f64::from)),
                prob1: best_aff_pose.and_then(|(_, a)| a.prob1.map(f64::from)),
                prob2: best_aff_pose.and_then(|(_, a)| a.prob2.map(f64::from)),
                rmsd_to_anchor_a: best_aff_pose
                    .and_then(|(_, a)| a.rmsd_to_anchor_a.map(f64::from)),
                decoy_inflation_suppressed: None,
                distant_rescue_credit: None,
                source_engine: if !row.best_source_engine.is_empty() {
                    Some(row.best_source_engine.clone())
                } else {
                    top_pose.map(|p| p.source_engine.clone())
                },
                msa_source: row
                    .boltz2_msa_source
                    .clone()
                    .or_else(|| best_aff_pose.and_then(|(_, a)| a.msa_source.clone())),
                n_msa: best_aff_pose.and_then(|(_, a)| a.n_msa),
            }
        })
        .collect()
}

fn candidate_from_run(run_id: u32, res: &DockingJobResult) -> PredictionCandidate {
    let summary = res.boltz2_affinity.as_ref();
    let best_aff_pose = res
        .poses
        .iter()
        .filter_map(|p| p.boltz2_affinity.as_ref().map(|a| (p, a)))
        .min_by_key(|(_, a)| a.affinity_rank);
    let top_pose = best_aff_pose
        .map(|(p, _)| p)
        .or_else(|| res.poses.first());

    let label = res
        .ligand_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            top_pose
                .and_then(|p| p.source_pose_tag.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or(res.complex_id.as_str())
        .to_string();

    let hc = summary.and_then(|s| s.hybrid_consensus.as_ref());
    let boltz2_top1_pk = best_aff_pose.map(|(_, a)| f64::from(a.est_pk));
    let boltz2_s_rank = summary
        .and_then(|s| s.best_s_rank)
        .map(f64::from)
        .or_else(|| best_aff_pose.map(|(_, a)| f64::from(a.s_rank)));

    PredictionCandidate {
        compound_id: label,
        ligand_id: res.ligand_id.clone(),
        run_id: Some(run_id),
        pose_id: summary
            .and_then(|s| s.best_affinity_pose_id)
            .or_else(|| top_pose.map(|p| p.pose_id)),
        hybrid_pk: summary
            .and_then(|s| s.hybrid_pk)
            .or_else(|| hc.map(|h| h.hybrid_pk))
            .map(f64::from)
            .or(boltz2_top1_pk),
        hybrid_s_rank: summary
            .and_then(|s| s.hybrid_s_rank)
            .or_else(|| hc.map(|h| h.hybrid_s_rank))
            .map(f64::from)
            .or(boltz2_s_rank),
        boltz2_top1_pk,
        boltz2_s_rank,
        binder_probability: summary
            .and_then(|s| s.best_p_bind)
            .map(f64::from)
            .or_else(|| best_aff_pose.map(|(_, a)| f64::from(a.p_bind))),
        cnn_affinity_pk: top_pose.and_then(|p| p.cnn_affinity_pk.map(f64::from)),
        cnn_score: top_pose.and_then(|p| p.cnn_score.map(f64::from)),
        native_score_kcal: top_pose
            .and_then(|p| p.native_score.or(Some(p.affinity_kcal)).map(f64::from)),
        head1: best_aff_pose.and_then(|(_, a)| a.head1.map(f64::from)),
        head2: best_aff_pose.and_then(|(_, a)| a.head2.map(f64::from)),
        prob1: best_aff_pose.and_then(|(_, a)| a.prob1.map(f64::from)),
        prob2: best_aff_pose.and_then(|(_, a)| a.prob2.map(f64::from)),
        rmsd_to_anchor_a: best_aff_pose.and_then(|(_, a)| a.rmsd_to_anchor_a.map(f64::from)),
        decoy_inflation_suppressed: hc.map(|h| f64::from(h.decoy_inflation_suppressed)),
        distant_rescue_credit: hc.map(|h| f64::from(h.distant_rescue_credit)),
        source_engine: top_pose.map(|p| p.source_engine.clone()),
        msa_source: summary
            .map(|s| s.msa_source.clone())
            .filter(|s| !s.is_empty()),
        n_msa: summary.map(|s| s.n_msa),
    }
}

fn pearson_and_ols(xs: &[f64], ys: &[f64]) -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>) {
    let n = xs.len();
    if n < 2 || ys.len() != n {
        return (None, None, None, None);
    }
    let nf = n as f64;
    let mx = xs.iter().sum::<f64>() / nf;
    let my = ys.iter().sum::<f64>() / nf;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    let mut sxy = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if sxx <= 1e-15 || syy <= 1e-15 {
        return (None, None, None, None);
    }
    let r = (sxy / (sxx * syy).sqrt()).clamp(-1.0, 1.0);
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let centered_rmse = {
        let mut ss = 0.0_f64;
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            let err = (y - my) - (x - mx);
            ss += err * err;
        }
        (ss / nf).sqrt()
    };
    (Some(r), Some(slope), Some(intercept), Some(centered_rmse))
}

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (vals[idx[j]] - vals[idx[i]]).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for k in i..j {
            ranks[idx[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Computes exact Spearman rank correlation (`average` tie ranks).
pub fn spearman_rho(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() < 2 || ys.len() != xs.len() {
        return None;
    }
    let rx = average_ranks(xs);
    let ry = average_ranks(ys);
    pearson_and_ols(&rx, &ry).0
}

/// Computes exact Kendall's tau-b with tie corrections.
pub fn kendall_tau_b(xs: &[f64], ys: &[f64]) -> Option<f64> {
    let n = xs.len();
    if n < 2 || ys.len() != n {
        return None;
    }
    let mut concordant = 0.0_f64;
    let mut discordant = 0.0_f64;
    let mut ties_x = 0.0_f64;
    let mut ties_y = 0.0_f64;
    let mut n_pairs = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            n_pairs += 1.0;
            let dx = xs[j] - xs[i];
            let dy = ys[j] - ys[i];
            let tx = dx.abs() <= 1e-12;
            let ty = dy.abs() <= 1e-12;
            if tx && ty {
                ties_x += 1.0;
                ties_y += 1.0;
            } else if tx {
                ties_x += 1.0;
            } else if ty {
                ties_y += 1.0;
            } else if dx * dy > 0.0 {
                concordant += 1.0;
            } else {
                discordant += 1.0;
            }
        }
    }
    let denom = ((n_pairs - ties_x) * (n_pairs - ties_y)).sqrt();
    if denom <= 1e-15 {
        return None;
    }
    Some(((concordant - discordant) / denom).clamp(-1.0, 1.0))
}

/// Computes binary ROC-AUC via Mann-Whitney U with exact 0.5 tie credit.
pub fn roc_auc(scores_higher_better: &[f64], is_active: &[bool]) -> Option<(f64, usize, usize)> {
    let n_pos = is_active.iter().filter(|&&a| a).count();
    let n_neg = is_active.len().saturating_sub(n_pos);
    if n_pos == 0 || n_neg == 0 || scores_higher_better.len() != is_active.len() {
        return None;
    }
    let mut u_sum = 0.0_f64;
    for (i, &sa) in scores_higher_better.iter().enumerate() {
        if !is_active[i] {
            continue;
        }
        for (j, &sn) in scores_higher_better.iter().enumerate() {
            if is_active[j] {
                continue;
            }
            if sa > sn + 1e-12 {
                u_sum += 1.0;
            } else if (sa - sn).abs() <= 1e-12 {
                u_sum += 0.5;
            }
        }
    }
    Some((u_sum / ((n_pos as f64) * (n_neg as f64)), n_pos, n_neg))
}

/// Computes Enrichment Factor at top fraction `frac` (e.g. `0.01`, `0.05`, `0.10`), breaking ties conservatively by worst order or mean within tie group.
pub fn enrichment_factor(scores_higher_better: &[f64], is_active: &[bool], frac: f64) -> Option<f64> {
    let n = scores_higher_better.len();
    if n == 0 || is_active.len() != n {
        return None;
    }
    let total_actives = is_active.iter().filter(|&&a| a).count();
    if total_actives == 0 {
        return None;
    }
    let k = ((n as f64) * frac).ceil().max(1.0) as usize;
    let k = k.min(n);

    // Deterministic descending order by score; within exact score ties, spread fractional active mass fairly.
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| scores_higher_better[b].total_cmp(&scores_higher_better[a]));

    let mut actives_found = 0.0_f64;
    let mut pos = 0;
    while pos < k {
        let score = scores_higher_better[idx[pos]];
        let mut end = pos + 1;
        while end < n && (scores_higher_better[idx[end]] - score).abs() <= 1e-12 {
            end += 1;
        }
        let group_len = end - pos;
        let group_actives = (pos..end).filter(|&g| is_active[idx[g]]).count() as f64;
        if end <= k {
            actives_found += group_actives;
        } else {
            let take = (k - pos) as f64;
            actives_found += group_actives * (take / (group_len as f64));
        }
        pos = end;
    }

    let base_rate = (total_actives as f64) / (n as f64);
    let top_rate = actives_found / (k as f64);
    Some(top_rate / base_rate)
}

fn evaluate_single_method<F>(
    method_id: &str,
    label: &str,
    higher_is_better: bool,
    unit: &str,
    points: &[AffinityValidationPoint],
    extract: F,
) -> Option<AffinityMethodStats>
where
    F: Fn(&AffinityValidationPoint) -> Option<f64>,
{
    let mut exp_vals = Vec::new();
    let mut raw_preds = Vec::new();
    let mut corr_preds = Vec::new();
    let mut actives = Vec::new();

    for pt in points {
        let Some(p) = extract(pt).filter(|v| v.is_finite()) else {
            continue;
        };
        exp_vals.push(pt.experimental_pk);
        raw_preds.push(p);
        corr_preds.push(if higher_is_better { p } else { -p });
        actives.push(pt.is_active);
    }

    let n_matched = exp_vals.len();
    if n_matched < 2 {
        return None;
    }

    let (pearson_r, ols_slope, ols_intercept, centered_rmse_pk) =
        pearson_and_ols(&exp_vals, &corr_preds);
    let spearman = spearman_rho(&exp_vals, &corr_preds);
    let kendall = kendall_tau_b(&exp_vals, &corr_preds);

    let (rmse_pk, mae_pk) = if unit == "pK" {
        let nf = n_matched as f64;
        let mut sq = 0.0_f64;
        let mut abs_sum = 0.0_f64;
        for (&e, &p) in exp_vals.iter().zip(raw_preds.iter()) {
            let d = p - e;
            sq += d * d;
            abs_sum += d.abs();
        }
        (Some((sq / nf).sqrt()), Some(abs_sum / nf))
    } else {
        (None, None)
    };

    let n_actives = actives.iter().filter(|&&a| a).count();
    let n_inactives = n_matched.saturating_sub(n_actives);
    let roc = roc_auc(&corr_preds, &actives).map(|(auc, _, _)| auc);
    let ef1 = enrichment_factor(&corr_preds, &actives, 0.01);
    let ef5 = enrichment_factor(&corr_preds, &actives, 0.05);
    let ef10 = enrichment_factor(&corr_preds, &actives, 0.10);

    Some(AffinityMethodStats {
        method_id: method_id.to_string(),
        label: label.to_string(),
        higher_is_better,
        unit: unit.to_string(),
        n_matched,
        spearman_rho: spearman,
        pearson_r,
        kendall_tau_b: kendall,
        rmse_pk,
        mae_pk,
        centered_rmse_pk,
        ols_slope,
        ols_intercept,
        roc_auc: roc,
        n_actives,
        n_inactives,
        ef_1pct: ef1,
        ef_5pct: ef5,
        ef_10pct: ef10,
    })
}

/// Evaluates statistical agreement between predicted affinity/docking runs and experimental pK assays.
pub(crate) fn evaluate_affinity_benchmark_impl(
    core: &StudioCore,
    req: AffinityValidationRequest,
) -> Result<AffinityValidationReport, CoreError> {
    if !req.active_cutoff_pk.is_finite() {
        return Err(CoreError::InvalidDockingConfig {
            field: "active_cutoff_pk".to_string(),
            reason: "active_cutoff_pk must be finite".to_string(),
        });
    }

    let (exp_map, total_experimental, duplicate_experimental_keys, duplicate_compound_ids) =
        collect_experimental_map(&req)?;
    if exp_map.is_empty() {
        return Err(CoreError::InvalidDockingConfig {
            field: "experimental_csv".to_string(),
            reason: "provide at least one experimental activity row (CSV, SDF tags, or structured entries)"
                .to_string(),
        });
    }

    let mut source_parts = Vec::new();
    let mut candidates: Vec<PredictionCandidate> = Vec::new();

    if let Some(ref bid) = req.batch_id {
        let rep = core.get_batch_report(bid)?;
        source_parts.push(format!("batch:{}", rep.batch_id));
        candidates.extend(candidate_from_batch(&rep));
    }

    for &rid in &req.run_ids {
        if let Some(stored) = core.get_docking_run(rid) {
            source_parts.push(format!("run:{rid}"));
            candidates.push(candidate_from_run(rid, &stored.result));
        }
    }

    // Fallback: if neither batch_id nor run_ids was supplied, inspect latest stored batch or recent runs.
    if req.batch_id.is_none() && req.run_ids.is_empty() {
        if let Some(latest_batch) = core.batch_state().list_reports().into_iter().last() {
            source_parts.push(format!("batch:{}", latest_batch.batch_id));
            candidates.extend(candidate_from_batch(&latest_batch));
        } else {
            let runs = core.list_docking_runs();
            for stored in runs {
                candidates.push(candidate_from_run(stored.run_id, &stored.result));
            }
            if !candidates.is_empty() {
                source_parts.push("run_store".to_string());
            }
        }
    }

    if candidates.is_empty() {
        return Err(CoreError::BatchNotFound(
            req.batch_id
                .clone()
                .unwrap_or_else(|| "no completed batch or docking runs available for validation".to_string()),
        ));
    }

    let total_predictions = candidates.len();
    let mut points = Vec::new();
    let mut unmatched_compounds = Vec::new();

    for cand in candidates {
        let mut keys = Vec::new();
        keys.push(canonical_compound_key(&cand.compound_id));
        if let Some(ref lid) = cand.ligand_id {
            let lk = canonical_compound_key(lid);
            if !keys.contains(&lk) {
                keys.push(lk);
            }
        }
        // Also try matching base name without index prefix/suffix or whitespace.
        let found = keys
            .iter()
            .find_map(|k| exp_map.get(k))
            .cloned();

        let Some((matched_id, exp_pk)) = found else {
            unmatched_compounds.push(cand.compound_id);
            continue;
        };

        points.push(AffinityValidationPoint {
            compound_id: matched_id,
            ligand_id: cand.ligand_id,
            run_id: cand.run_id,
            pose_id: cand.pose_id,
            experimental_pk: exp_pk,
            is_active: exp_pk >= req.active_cutoff_pk,
            hybrid_pk: cand.hybrid_pk,
            hybrid_s_rank: cand.hybrid_s_rank,
            boltz2_top1_pk: cand.boltz2_top1_pk,
            boltz2_s_rank: cand.boltz2_s_rank,
            binder_probability: cand.binder_probability,
            cnn_affinity_pk: cand.cnn_affinity_pk,
            cnn_score: cand.cnn_score,
            native_score_kcal: cand.native_score_kcal,
            head1: cand.head1,
            head2: cand.head2,
            prob1: cand.prob1,
            prob2: cand.prob2,
            rmsd_to_anchor_a: cand.rmsd_to_anchor_a,
            decoy_inflation_suppressed: cand.decoy_inflation_suppressed,
            distant_rescue_credit: cand.distant_rescue_credit,
            source_engine: cand.source_engine,
            msa_source: cand.msa_source,
            n_msa: cand.n_msa,
        });
    }

    let common_points: Vec<AffinityValidationPoint> = points
        .iter()
        .filter(|pt| {
            let has_any = [
                pt.hybrid_pk,
                pt.boltz2_top1_pk,
                pt.cnn_affinity_pk,
                pt.native_score_kcal,
            ]
            .into_iter()
            .flatten()
            .filter(|v| v.is_finite())
            .count();
            let active_cols = [
                points.iter().any(|q| q.hybrid_pk.is_some_and(f64::is_finite)),
                points.iter().any(|q| q.boltz2_top1_pk.is_some_and(f64::is_finite)),
                points.iter().any(|q| q.cnn_affinity_pk.is_some_and(f64::is_finite)),
                points.iter().any(|q| q.native_score_kcal.is_some_and(f64::is_finite)),
            ]
            .into_iter()
            .filter(|&b| b)
            .count();
            active_cols == 0 || has_any == active_cols
        })
        .cloned()
        .collect();
    let common_n_matched = common_points.len();
    let eval_points: &[AffinityValidationPoint] = if req.paired_common_only && !common_points.is_empty() {
        &common_points
    } else {
        &points
    };

    let mut methods = Vec::new();
    if let Some(m) = evaluate_single_method("hybrid_pk", "Boltz-2 Hybrid pK", true, "pK", eval_points, |p| p.hybrid_pk) {
        methods.push(m);
    }
    if let Some(m) = evaluate_single_method("hybrid_s_rank", "Boltz-2 Hybrid S_rank", true, "S_rank", eval_points, |p| p.hybrid_s_rank) {
        methods.push(m);
    }
    if let Some(m) = evaluate_single_method("boltz2_top1_pk", "Boltz-2 Standard Top-1 pK", true, "pK", eval_points, |p| p.boltz2_top1_pk) {
        methods.push(m);
    }
    if let Some(m) = evaluate_single_method("binder_probability", "Boltz-2 Binder Prob P_bind", true, "prob", eval_points, |p| p.binder_probability) {
        methods.push(m);
    }
    if let Some(m) = evaluate_single_method("cnn_affinity_pk", "GNINA 3-CNN Affinity pK", true, "pK", eval_points, |p| p.cnn_affinity_pk) {
        methods.push(m);
    }
    if let Some(m) = evaluate_single_method("native_score_kcal", "Physical Native (-kcal/mol)", false, "kcal/mol", eval_points, |p| p.native_score_kcal) {
        methods.push(m);
    }

    let primary_method_id = methods
        .first()
        .map(|m| m.method_id.clone())
        .unwrap_or_else(|| "hybrid_pk".to_string());

    Ok(AffinityValidationReport {
        source_label: source_parts.join("+"),
        total_predictions,
        total_experimental,
        matched_count: points.len(),
        unmatched_compounds,
        active_cutoff_pk: req.active_cutoff_pk,
        primary_method_id,
        duplicate_experimental_keys,
        duplicate_compound_ids,
        common_n_matched,
        methods,
        points,
    })
}

/// Helper used internally by tests & callers that validate against explicit `HashMap` / `BatchDockingReport`.
#[allow(dead_code)]
pub(crate) fn _normalize_lookup(map: &HashMap<String, f64>, raw: &str) -> Option<f64> {
    map.get(&canonical_compound_key(raw)).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_conversions_and_rank_stats_are_exact() {
        assert!((convert_to_pk(10.0, ExperimentalActivityUnit::KiNm).unwrap() - 8.0).abs() < 1e-12);
        assert!((convert_to_pk(1.0, ExperimentalActivityUnit::Ic50Um).unwrap() - 6.0).abs() < 1e-12);
        let dg_pk = convert_to_pk(-9.551, ExperimentalActivityUnit::DeltaGKcalMol).unwrap();
        assert!((dg_pk - 7.0).abs() < 0.01);

        let x = [1.0, 2.0, 2.0, 4.0, 5.0];
        let y = [2.0, 3.0, 3.0, 5.0, 6.0];
        assert!((spearman_rho(&x, &y).unwrap() - 1.0).abs() < 1e-12);
        assert!((kendall_tau_b(&x, &y).unwrap() - 1.0).abs() < 1e-12);

        let (auc, np, nn) = roc_auc(&[0.9, 0.8, 0.2, 0.1], &[true, true, false, false]).unwrap();
        assert_eq!((np, nn), (2, 2));
        assert!((auc - 1.0).abs() < 1e-12);
        let ef50 = enrichment_factor(&[0.9, 0.8, 0.2, 0.1], &[true, true, false, false], 0.5).unwrap();
        assert!((ef50 - 2.0).abs() < 1e-12);
    }

    #[test]
    fn csv_and_sdf_experimental_parsers_handle_chembl_and_sdf_tags() {
        let csv = "\u{feff}molecule_chembl_id,standard_value,standard_units\nCHEMBL1,10,nM\nCHEMBL2,1.0,uM\n";
        let rows = parse_experimental_csv(csv, ExperimentalActivityUnit::Pk).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, "CHEMBL1");
        assert!((rows[0].1 - 8.0).abs() < 1e-12);
        assert!((rows[1].1 - 6.0).abs() < 1e-12);

        let sdf = "MOL_A\n  Mrv\n\n  0  0  0\nM  END\n> <experimental_pK>\n8.75\n\n$$$$\nMOL_B\n\n\n  0  0  0\nM  END\n> <Ki_nM>\n100\n\n$$$$\n";
        let sdf_rows = parse_experimental_sdf(sdf, ExperimentalActivityUnit::Pk).unwrap();
        assert_eq!(sdf_rows.len(), 2);
        assert_eq!(sdf_rows[0].0, "MOL_A");
        assert!((sdf_rows[0].1 - 8.75).abs() < 1e-12);
        assert_eq!(sdf_rows[1].0, "MOL_B");
        assert!((sdf_rows[1].1 - 7.0).abs() < 1e-12);
    }

    #[test]
    fn scipy_and_sklearn_golden_reference_vectors_match_to_1e9() {
        let exp = [5.1, 6.2, 6.2, 7.4, 8.1, 8.1, 9.0, 9.5];
        let pred = [5.3, 6.0, 6.4, 7.1, 8.3, 7.8, 8.3, 9.2];
        let actives = [false, false, false, false, true, true, true, true];

        let (r, _, _, _) = pearson_and_ols(&exp, &pred);
        let rho = spearman_rho(&exp, &pred).unwrap();
        let tau = kendall_tau_b(&exp, &pred).unwrap();
        let (auc, _, _) = roc_auc(&pred, &actives).unwrap();

        assert!((r.unwrap() - 0.9823487243485444).abs() < 1e-9);
        assert!((rho - 0.9757754965005868).abs() < 1e-9);
        assert!((tau - 0.9435641951204965).abs() < 1e-9);
        assert!((auc - 1.0).abs() < 1e-12);

        // Interleaved ROC with tied score 0.7 -> exact 0.875
        let (auc_tie, _, _) = roc_auc(&[0.9, 0.7, 0.7, 0.4], &[true, false, true, false]).unwrap();
        assert!((auc_tie - 0.875).abs() < 1e-12);

        // Duplicate experimental keys average cleanly and record duplicate diagnostics
        let req = AffinityValidationRequest {
            experimental_csv: Some(
                "compound_id,pK\nCPD_1,8.0\ncpd_1.sdf,9.0\nCPD_2,6.0\n".to_string(),
            ),
            ..Default::default()
        };
        let (map, raw_n, dup_n, dup_ids) = collect_experimental_map(&req).unwrap();
        assert_eq!(raw_n, 3);
        assert_eq!(dup_n, 1);
        assert_eq!(dup_ids.len(), 1);
        assert!((map.get("cpd_1").unwrap().1 - 8.5).abs() < 1e-12);
    }
}
