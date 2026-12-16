use apex_ga::{reference_run_seeds, GaSettings, Problem};
use serde::Deserialize;
use std::{fs, path::PathBuf};

#[derive(Deserialize)]
struct Prepared {
    decode: apex_ga::decode::DecodeArgs,
    scorer: apex_ga::score::Scorer,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = PathBuf::from(std::env::args_os().nth(1).ok_or("expected fixture directory")?);
    let mut prepared: Prepared = serde_json::from_slice(&fs::read(fixture.join("prepared.json"))?)?;
    let raw = fs::read(fixture.join("grid.f64"))?;
    assert_eq!(raw.len(), prepared.scorer.gdim.iter().product::<usize>() * 8);
    prepared.scorer.grids = raw.chunks_exact(8).map(|x| f64::from_le_bytes(x.try_into().unwrap())).collect();
    let heavy = prepared.scorer.heavy.clone();
    let problem = Problem::new(prepared.decode, prepared.scorer, &heavy)?;
    let full = std::env::args().any(|arg| arg == "--full");
    if full {
        let settings = GaSettings { n_runs: 10, ..GaSettings::default() };
        let outcome = apex_ga::run(&problem, &settings, 20261201)?;
        let candidates: Vec<_> = outcome.candidates.iter().map(|c| serde_json::json!({
            "run": c.run, "grid": c.score, "ga_grid": c.ga_score, "xyz": c.coords,
            "rotvec": c.rotvec, "trans": c.trans, "tors": c.tors,
            "polish_evals": c.polish_evals, "hit_budget": c.hit_budget,
        })).collect();
        let runs: Vec<_> = outcome.runs.iter().map(|r| serde_json::json!({
            "status": r.status, "n_evals": r.n_evals, "n_invalid": r.n_invalid,
            "n_dup": r.n_dup, "ga_best": r.ga_best,
        })).collect();
        println!("{}", serde_json::json!({"cands": candidates, "runs": runs}));
        return Ok(());
    }
    let state = reference_run_seeds(20261201, 1)[0];
    let result = problem.trace_run(&GaSettings::default(), state);
    println!("{}", serde_json::json!({
        "status": result.status, "chroms": result.chroms, "grid_scores": result.scores,
        "rts": result.rts, "niche": result.niche, "cnt": result.cnt, "ops": result.ops,
        "init_best": result.init_best,
    }));
    Ok(())
}
