use apex_ga::prepare::receptor::Receptor;
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("expected receptor.pdbqt")?;
    let receptor = Receptor::from_pdbqt(&fs::read_to_string(path)?)?;
    let output = serde_json::json!({
        "elem": receptor.elem,
        "xyz": receptor.xyz,
        "metals": receptor.metals,
        "neighbors": receptor.neighbors,
        "ptype": receptor.ptype,
        "donor_h": receptor.donor_h,
    });
    serde_json::to_writer(std::io::stdout().lock(), &output)?;
    Ok(())
}
