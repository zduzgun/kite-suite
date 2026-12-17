use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::BufReader,
    path::Path,
};

pub(crate) const MODELS: [&str; 3] = [
    "dense_1_3",
    "dense_1_3_PT_KD_3",
    "crossdock_default2018_KD_4",
];

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Scores {
    pub(crate) models: [String; 3],
    pub(crate) cases: Vec<Case>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Case {
    pub(crate) case_id: String,
    pub(crate) poses: Vec<Pose>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Pose {
    pub(crate) pose_id: String,
    pub(crate) scores: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) affinities_pk: Option<[f32; 3]>,
}

#[derive(Serialize)]
pub struct Report {
    models: [&'static str; 3],
    absolute_tolerance: f64,
    pub passed: bool,
    cases: Vec<CaseReport>,
}

#[derive(Serialize)]
struct CaseReport {
    case_id: String,
    pose_count: usize,
    max_abs_error_per_model: [f64; 3],
    max_abs_error_ensemble: f64,
    poses_outside_tolerance: usize,
    reference_top1_per_model: [String; 3],
    candidate_top1_per_model: [String; 3],
    reference_top1_ensemble: String,
    candidate_top1_ensemble: String,
    reference_ensemble_margin: Option<f64>,
}

pub fn read(path: &Path) -> Result<Scores, String> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_reader(BufReader::new(file)).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn compare(reference: &Scores, candidate: &Scores, tolerance: f64) -> Result<Report, String> {
    if !tolerance.is_finite() || !(0.0..=1.0).contains(&tolerance) {
        return Err("absolute tolerance must be finite and between 0 and 1".into());
    }
    let refs = index_cases(reference, "reference")?;
    let observed = index_cases(candidate, "candidate")?;
    if !refs.keys().eq(observed.keys()) {
        return Err("reference and candidate case IDs differ".into());
    }

    let mut cases = Vec::with_capacity(refs.len());
    for (id, case) in refs {
        cases.push(compare_case(case, observed[id], tolerance)?);
    }
    let passed = cases.iter().all(|case| {
        case.poses_outside_tolerance == 0
            && case.reference_top1_per_model == case.candidate_top1_per_model
            && case.reference_top1_ensemble == case.candidate_top1_ensemble
    });
    Ok(Report {
        models: MODELS,
        absolute_tolerance: tolerance,
        passed,
        cases,
    })
}

fn index_cases<'a>(data: &'a Scores, label: &str) -> Result<BTreeMap<&'a str, &'a Case>, String> {
    if data.models.iter().map(String::as_str).ne(MODELS) {
        return Err(format!(
            "{label}: expected models in GNINA v1.3.3 ensemble order"
        ));
    }
    if data.cases.is_empty() {
        return Err(format!("{label}: empty case set"));
    }
    let mut cases = BTreeMap::new();
    for case in &data.cases {
        if case.case_id.trim().is_empty() || cases.insert(case.case_id.as_str(), case).is_some() {
            return Err(format!(
                "{label}: blank or duplicate case ID {:?}",
                case.case_id
            ));
        }
        if case.poses.is_empty() {
            return Err(format!("{label}: no poses in {}", case.case_id));
        }
        let mut ids = BTreeSet::new();
        for pose in &case.poses {
            if pose.pose_id.trim().is_empty() || !ids.insert(pose.pose_id.as_str()) {
                return Err(format!(
                    "{label}/{}: blank or duplicate pose ID {:?}",
                    case.case_id, pose.pose_id
                ));
            }
            if !pose.scores.iter().all(|score| (0.0..=1.0).contains(score)) {
                return Err(format!(
                    "{label}/{}/{}: expected finite scores in [0, 1]",
                    case.case_id, pose.pose_id
                ));
            }
        }
    }
    Ok(cases)
}

fn compare_case(reference: &Case, candidate: &Case, tolerance: f64) -> Result<CaseReport, String> {
    let observed: BTreeMap<_, _> = candidate
        .poses
        .iter()
        .map(|p| (p.pose_id.as_str(), p))
        .collect();
    let mut pairs = Vec::with_capacity(reference.poses.len());
    if observed.len() != reference.poses.len() {
        return Err(format!("{}: pose counts differ", reference.case_id));
    }
    for p in &reference.poses {
        let q = observed
            .get(p.pose_id.as_str())
            .ok_or_else(|| format!("{}: candidate lacks pose {}", reference.case_id, p.pose_id))?;
        pairs.push((p, *q));
    }

    let mut max_error = [0.0_f64; 3];
    let mut max_mean_error = 0.0_f64;
    let mut outside = 0;
    for (p, q) in &pairs {
        let errors: [f64; 3] =
            std::array::from_fn(|i| (f64::from(p.scores[i]) - f64::from(q.scores[i])).abs());
        for (max, error) in max_error.iter_mut().zip(errors) {
            *max = max.max(error);
        }
        let mean_error = (f64::from(ensemble(p)) - f64::from(ensemble(q))).abs();
        max_mean_error = max_mean_error.max(mean_error);
        outside += usize::from(mean_error > tolerance || errors.iter().any(|&e| e > tolerance));
    }

    // Keep original input order for ties, even when candidate records were reordered.
    let ref_ranks: Vec<_> = pairs.iter().map(|&(p, _)| p).collect();
    let candidate_ranks: Vec<_> = pairs.iter().map(|&(_, q)| q).collect();
    let ref_top = winner(&ref_ranks, ensemble);
    let next = ref_ranks
        .iter()
        .copied()
        .filter(|p| p.pose_id != ref_top.pose_id)
        .map(ensemble)
        .reduce(f32::max);

    Ok(CaseReport {
        case_id: reference.case_id.clone(),
        pose_count: pairs.len(),
        max_abs_error_per_model: max_error,
        max_abs_error_ensemble: max_mean_error,
        poses_outside_tolerance: outside,
        reference_top1_per_model: std::array::from_fn(|i| {
            winner(&ref_ranks, |p| p.scores[i]).pose_id.clone()
        }),
        candidate_top1_per_model: std::array::from_fn(|i| {
            winner(&candidate_ranks, |p| p.scores[i]).pose_id.clone()
        }),
        reference_top1_ensemble: ref_top.pose_id.clone(),
        candidate_top1_ensemble: winner(&candidate_ranks, ensemble).pose_id.clone(),
        reference_ensemble_margin: next.map(|n| f64::from(ensemble(ref_top)) - f64::from(n)),
    })
}

pub(crate) fn ensemble(pose: &Pose) -> f32 {
    (pose.scores.into_iter().map(f64::from).sum::<f64>() / 3.0) as f32
}

fn winner<'a>(poses: &[&'a Pose], score: impl Fn(&Pose) -> f32) -> &'a Pose {
    let mut best = poses[0];
    let mut best_score = score(best);
    for &pose in &poses[1..] {
        let value = score(pose);
        if value > best_score {
            best = pose;
            best_score = value;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(poses: &[(&str, f32)]) -> Scores {
        Scores {
            models: MODELS.map(str::to_owned),
            cases: vec![Case {
                case_id: "dev".to_owned(),
                poses: poses
                    .iter()
                    .map(|&(id, score)| Pose {
                        pose_id: id.to_owned(),
                        scores: [score; 3],
                        affinities_pk: None,
                    })
                    .collect(),
            }],
        }
    }

    #[test]
    fn scores_within_tolerance_can_still_change_top1() {
        let reference = scores(&[("a", 0.50001), ("b", 0.5)]);
        let candidate = scores(&[("a", 0.5), ("b", 0.50001)]);
        let result = compare(&reference, &candidate, 0.0001).unwrap();
        assert_eq!(result.cases[0].poses_outside_tolerance, 0);
        assert!(!result.passed);
    }

    #[test]
    fn tied_candidates_keep_reference_order() {
        let reference = scores(&[("a", 0.5), ("b", 0.5)]);
        let candidate = scores(&[("b", 0.5), ("a", 0.5)]);
        let result = compare(&reference, &candidate, 0.0).unwrap();
        assert!(result.passed);
        assert_eq!(result.cases[0].candidate_top1_ensemble, "a");
    }

    #[test]
    fn duplicate_and_missing_ids_are_rejected() {
        let reference = scores(&[("a", 0.5), ("b", 0.5)]);
        assert!(compare(&reference, &scores(&[("a", 0.5), ("a", 0.5)]), 0.0).is_err());
        assert!(compare(&reference, &scores(&[("a", 0.5), ("c", 0.5)]), 0.0).is_err());
    }
}
