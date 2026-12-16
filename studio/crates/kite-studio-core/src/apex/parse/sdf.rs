//! Hardened V2000 & V3000 SDF pose and SD-tag parser (including `hybrid_candidates.sdf`).

use crate::CoreError;

#[derive(Debug, Clone)]
pub(crate) struct ParsedSdfPose {
    pub title: String,
    pub coords: Vec<f32>,
    pub elements: Vec<String>,
    pub energy_score: Option<f32>,
    pub cnn_score: Option<f32>,
    pub cnn_affinity: Option<f32>,
    pub cnn_rank: Option<u32>,
    pub engine_rank: Option<u32>,
    pub src_engine: Option<String>,
    pub model_scores: Option<[f32; 3]>,
    pub hybrid_slot: Option<u32>,
    pub hybrid_role: Option<String>,
    pub rmsd_to_anchor_a: Option<f32>,
    pub pool_index: Option<u32>,
}

fn extract_tag_inner(tag_line: &str) -> &str {
    let trimmed = tag_line.trim();
    if let Some(s) = trimmed.find('<') {
        if let Some(e) = trimmed[s + 1..].find('>') {
            return trimmed[s + 1..s + 1 + e].trim();
        }
    }
    trimmed
}

fn parse_v2000_sdf_atoms(
    lines: &[&str],
    counts_idx: usize,
    n_atoms: usize,
    expected_heavy: usize,
    centroid: [f64; 3],
) -> Result<(Vec<f32>, Vec<String>, usize), CoreError> {
    let mut coords = Vec::with_capacity(expected_heavy * 3);
    let mut elements = Vec::with_capacity(expected_heavy);
    let mut parsed_heavy = 0usize;
    for line in lines.iter().skip(counts_idx + 1).take(n_atoms) {
        let fixed_parsed = if line.len() >= 34 {
            let x_s = line.get(0..10).map(str::trim).unwrap_or("");
            let y_s = line.get(10..20).map(str::trim).unwrap_or("");
            let z_s = line.get(20..30).map(str::trim).unwrap_or("");
            let el_s = line.get(31..34).map(str::trim).unwrap_or("");
            match (x_s.parse::<f64>(), y_s.parse::<f64>(), z_s.parse::<f64>()) {
                (Ok(x), Ok(y), Ok(z)) if !el_s.is_empty() => {
                    Some((x, y, z, el_s.to_ascii_uppercase()))
                }
                _ => None,
            }
        } else {
            None
        };

        let (x, y, z, elem) = if let Some(parsed) = fixed_parsed {
            parsed
        } else {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 4 {
                continue;
            }
            let elem = parts[3].to_ascii_uppercase();
            let (Ok(x), Ok(y), Ok(z)) = (
                parts[0].parse::<f64>(),
                parts[1].parse::<f64>(),
                parts[2].parse::<f64>(),
            ) else {
                return Err(CoreError::ExternalBinaryFailed {
                    message: "invalid SDF coordinate in poses.sdf".to_string(),
                    detail: Some(line.to_string()),
                });
            };
            (x, y, z, elem)
        };

        if n_atoms > expected_heavy && (elem == "H" || elem == "D") {
            continue;
        }
        coords.push((x - centroid[0]) as f32);
        coords.push((y - centroid[1]) as f32);
        coords.push((z - centroid[2]) as f32);
        elements.push(elem);
        parsed_heavy += 1;
    }
    Ok((coords, elements, parsed_heavy))
}

fn parse_v3000_sdf_atoms(
    lines: &[&str],
    expected_heavy: usize,
    centroid: [f64; 3],
) -> Result<(Vec<f32>, Vec<String>, usize), CoreError> {
    let mut logical_lines: Vec<String> = Vec::new();
    let mut pending = String::new();
    for raw_line in lines.iter().skip(4) {
        let ts = raw_line.trim_start();
        if ts.starts_with("M  END") || ts.starts_with('>') {
            break;
        }
        if let Some(rest) = raw_line.strip_prefix("M  V30 ") {
            let te = rest.trim_end();
            if let Some(without_hyphen) = te.strip_suffix('-') {
                pending.push_str(without_hyphen);
            } else {
                pending.push_str(te);
                logical_lines.push(std::mem::take(&mut pending));
            }
        }
    }
    if !pending.is_empty() {
        logical_lines.push(pending);
    }

    let mut raw_atoms = Vec::new();
    let mut in_atom = false;
    for stmt in &logical_lines {
        let s = stmt.trim();
        if s.eq_ignore_ascii_case("BEGIN ATOM") {
            in_atom = true;
            continue;
        }
        if s.eq_ignore_ascii_case("END ATOM") {
            in_atom = false;
            continue;
        }
        if in_atom {
            let parts: Vec<&str> = s.split_whitespace().collect();
            if parts.len() >= 5 {
                let elem = parts[1].trim_matches('"').trim().to_ascii_uppercase();
                let (Ok(x), Ok(y), Ok(z)) = (
                    parts[2].parse::<f64>(),
                    parts[3].parse::<f64>(),
                    parts[4].parse::<f64>(),
                ) else {
                    return Err(CoreError::ExternalBinaryFailed {
                        message: "invalid V3000 SDF atom coordinate".to_string(),
                        detail: Some(s.to_string()),
                    });
                };
                raw_atoms.push((x, y, z, elem));
            }
        }
    }

    let total = raw_atoms.len();
    let mut coords = Vec::with_capacity(expected_heavy * 3);
    let mut elements = Vec::with_capacity(expected_heavy);
    let mut parsed_heavy = 0usize;
    for (x, y, z, elem) in raw_atoms {
        if total > expected_heavy && (elem == "H" || elem == "D") {
            continue;
        }
        coords.push((x - centroid[0]) as f32);
        coords.push((y - centroid[1]) as f32);
        coords.push((z - centroid[2]) as f32);
        elements.push(elem);
        parsed_heavy += 1;
    }
    Ok((coords, elements, parsed_heavy))
}

pub(crate) fn parse_sdf_poses(
    sdf_text: &str,
    expected_heavy: usize,
    centroid: [f64; 3],
) -> Result<Vec<ParsedSdfPose>, CoreError> {
    let mut poses = Vec::new();
    for block in sdf_text.split("$$$$") {
        let trimmed = block.trim_matches(|c| c == '\r' || c == '\n');
        if trimmed.trim().is_empty() {
            continue;
        }
        let lines: Vec<&str> = trimmed.lines().collect();
        if lines.len() < 5 {
            continue;
        }
        let title = lines.first().map(|l| l.trim().to_string()).unwrap_or_default();
        let counts_idx = lines
            .iter()
            .position(|l| l.contains("V2000") || l.contains("V3000"))
            .unwrap_or(3);
        let counts_line = lines.get(counts_idx).copied().unwrap_or("");
        let is_v3000 = counts_line.to_ascii_uppercase().contains("V3000");

        let (coords, elements, parsed_heavy) = if is_v3000 {
            parse_v3000_sdf_atoms(&lines, expected_heavy, centroid)?
        } else {
            let n_atoms = counts_line
                .get(0..3)
                .and_then(|s| s.trim().parse::<usize>().ok())
                .or_else(|| {
                    counts_line
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                })
                .ok_or_else(|| CoreError::ExternalBinaryFailed {
                    message: "failed to parse SDF atom count in poses.sdf".to_string(),
                    detail: Some(counts_line.to_string()),
                })?;
            parse_v2000_sdf_atoms(&lines, counts_idx, n_atoms, expected_heavy, centroid)?
        };

        if parsed_heavy != expected_heavy {
            return Err(CoreError::ExternalBinaryFailed {
                message: format!(
                    "poses.sdf atom count mismatch: expected {expected_heavy} heavy atoms, got {parsed_heavy}"
                ),
                detail: None,
            });
        }

        let mut energy_score: Option<f32> = None;
        let mut cnn_score: Option<f32> = None;
        let mut cnn_affinity: Option<f32> = None;
        let mut cnn_rank: Option<u32> = None;
        let mut engine_rank: Option<u32> = None;
        let mut src_engine: Option<String> = None;
        let mut m_scores = [None::<f32>; 3];
        let mut hybrid_slot: Option<u32> = None;
        let mut hybrid_role: Option<String> = None;
        let mut rmsd_to_anchor_a: Option<f32> = None;
        let mut pool_index: Option<u32> = None;

        for i in 0..lines.len() {
            let l = lines[i].trim();
            if !l.starts_with('>') {
                continue;
            }
            let inner_up = extract_tag_inner(l).to_ascii_uppercase();
            let val = lines.get(i + 1).map(|v| v.trim()).unwrap_or("");
            if val.is_empty() {
                continue;
            }
            match inner_up.as_str() {
                "KITE3_NATIVE_SCORE" | "KITE3_SCORE" | "VINA_SCORE" | "DOCK_SCORE"
                | "AFFINITY_KCAL" | "AFFINITY" | "SCORE" | "ENERGY"
                | "KITE3_AFFINITY_DG_KCAL" => {
                    if let Ok(v) = val.parse::<f32>() {
                        if inner_up == "KITE3_AFFINITY_DG_KCAL" || energy_score.is_none() {
                            energy_score = Some(v);
                        }
                    }
                }
                "CNNSCORE" | "CNN_SCORE" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cnn_score = Some(v);
                    }
                }
                "CNNAFFINITY" | "CNN_AFFINITY" | "CNN_AFFINITY_PK" => {
                    if let Ok(v) = val.parse::<f32>() {
                        cnn_affinity = Some(v);
                    }
                }
                "KITE3_CNN_RANK" | "CNN_RANK" => {
                    if let Ok(v) = val.parse::<u32>() {
                        cnn_rank = Some(v);
                    }
                }
                "KITE3_ENGINE_RANK" | "ENGINE_RANK" => {
                    if let Ok(v) = val.parse::<u32>() {
                        engine_rank = Some(v);
                    }
                }
                "KITE3_SOURCE_ENGINE" | "SOURCE_ENGINE" | "ENGINE" => {
                    src_engine = Some(val.to_string());
                }
                "KITE3_HYBRID_SLOT" | "HYBRID_SLOT" => {
                    hybrid_slot = val.parse::<u32>().ok();
                }
                "KITE3_HYBRID_ROLE" | "HYBRID_ROLE" => {
                    hybrid_role = Some(val.to_string());
                }
                "KITE3_RMSD_TO_ANCHOR_A" | "RMSD_TO_ANCHOR_A" => {
                    rmsd_to_anchor_a = val.parse::<f32>().ok();
                }
                "KITE3_POOL_INDEX" | "POOL_INDEX" => {
                    pool_index = val.parse::<u32>().ok();
                }
                "CNNSCORE_DENSE_1_3" => {
                    m_scores[0] = val.parse::<f32>().ok();
                }
                "CNNSCORE_DENSE_1_3_PT_KD_3" => {
                    m_scores[1] = val.parse::<f32>().ok();
                }
                "CNNSCORE_CROSSDOCK_DEFAULT2018_KD_4" => {
                    m_scores[2] = val.parse::<f32>().ok();
                }
                _ => {}
            }
        }

        let model_scores = match (m_scores[0], m_scores[1], m_scores[2]) {
            (Some(a), Some(b), Some(c)) => Some([a, b, c]),
            _ => None,
        };

        poses.push(ParsedSdfPose {
            title,
            coords,
            elements,
            energy_score,
            cnn_score,
            cnn_affinity,
            cnn_rank,
            engine_rank,
            src_engine,
            model_scores,
            hybrid_slot,
            hybrid_role,
            rmsd_to_anchor_a,
            pool_index,
        });
    }

    if poses.is_empty() {
        return Err(CoreError::ExternalBinaryFailed {
            message: "poses.sdf contained zero poses".to_string(),
            detail: None,
        });
    }
    Ok(poses)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hybrid_candidates_sdf_tags_and_title() {
        let sdf = "\
HYBRID_Slot_1_physical_anchor_qvina2_1_cnnRank12
  KITE3
\n  2  1  0  0  0  0  0  0  0  0999 V2000
    1.0000    2.0000    3.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.5000    2.0000    3.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
>  <KITE3_HYBRID_SLOT>
1

>  <KITE3_HYBRID_ROLE>
physical_anchor

>  <KITE3_RMSD_TO_ANCHOR_A>
0.0000

>  <KITE3_SOURCE_ENGINE>
qvina2

>  <KITE3_ENGINE_RANK>
1

>  <KITE3_CNN_RANK>
12

>  <KITE3_NATIVE_SCORE>
-9.45000

$$$$
";
        let poses = parse_sdf_poses(sdf, 2, [0.0, 0.0, 0.0]).expect("parse hybrid sdf");
        assert_eq!(poses.len(), 1);
        let p = &poses[0];
        assert_eq!(p.title, "HYBRID_Slot_1_physical_anchor_qvina2_1_cnnRank12");
        assert_eq!(p.hybrid_slot, Some(1));
        assert_eq!(p.hybrid_role.as_deref(), Some("physical_anchor"));
        assert_eq!(p.src_engine.as_deref(), Some("qvina2"));
        assert_eq!(p.engine_rank, Some(1));
        assert_eq!(p.cnn_rank, Some(12));
        assert_eq!(p.elements, vec!["C", "N"]);
    }
}
