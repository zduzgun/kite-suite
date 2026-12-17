use std::io::{self, Write};

const NOTICE: &str = include_str!("../NOTICE");
const BUNDLE: &str = include_str!(concat!(env!("OUT_DIR"), "/license-bundle.txt"));
const DETAILS: &str = "
F_Bench prepared-input edition, 2026-12-13. The original search and scoring code uses the supplied ligand branches and system math. The Meeko adaptation, Windows glibc adaptations and embedded model and parameter data are excluded. Third-party rights and all prior grants remain in force.
See LICENSING.md, PROVENANCE.md and RELINKING.md for component scope and provenance.

Run kite licenses --full for the complete embedded license and notice bundle.
";

#[cfg(feature = "standalone-cpu")]
const DATA_NOTICE: &str = "This local CPU executable embeds three GNINA ONNX models and the RDKit-derived MMFF94 parameters for internal evaluation.\n";
#[cfg(not(feature = "standalone-cpu"))]
const DATA_NOTICE: &str = "This build loads GNINA ONNX models and MMFF94 data from external files.\n";

pub fn show(full: bool) -> io::Result<()> {
    let mut out = io::stdout().lock();
    if full {
        out.write_all(BUNDLE.as_bytes())?;
    } else {
        out.write_all(NOTICE.as_bytes())?;
        out.write_all(DETAILS.as_bytes())?;
        out.write_all(DATA_NOTICE.as_bytes())?;
    }
    out.flush()
}
