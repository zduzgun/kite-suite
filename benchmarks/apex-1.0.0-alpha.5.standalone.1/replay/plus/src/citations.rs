use serde::Serialize;

#[derive(Clone, Copy, Serialize)]
pub(crate) struct Citation {
    component: &'static str,
    text: &'static str,
    doi: Option<&'static str>,
}

const KITE: Citation = Citation {
    component: "KITE Apex",
    text: concat!(
        "KITE Apex ",
        env!("CARGO_PKG_VERSION"),
        " (software release candidate)."
    ),
    doi: None,
};
const GNINA: Citation = Citation {
    component: "GNINA",
    text: "McNutt AT, Li Y, Meli R, Aggarwal R, Koes DR. GNINA 1.3: the next increment in molecular docking with deep learning. Journal of Cheminformatics 17, 28 (2025).",
    doi: Some("10.1186/s13321-025-00973-x"),
};
const QVINA: Citation = Citation {
    component: "QuickVina 2",
    text: "Alhossary A, Handoko SD, Mu Y, Kwoh CK. Fast, accurate, and reliable molecular docking with QuickVina 2. Bioinformatics 31, 2214-2216 (2015).",
    doi: Some("10.1093/bioinformatics/btv082"),
};
const VINA: Citation = Citation {
    component: "AutoDock Vina",
    text: "Trott O, Olson AJ. AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. Journal of Computational Chemistry 31, 455-461 (2010).",
    doi: Some("10.1002/jcc.21334"),
};

pub(crate) fn for_dock(engines: &[&str]) -> Vec<Citation> {
    let mut entries = vec![KITE, GNINA];
    if engines.contains(&"qvina2") {
        entries.push(QVINA);
    }
    if engines.contains(&"qvina2") || engines.contains(&"gnina") {
        entries.push(VINA);
    }
    if engines.contains(&"kite2") {
        entries.push(Citation {
            component: "KITE2",
            text: "KITE2 v1 (Boltz-2 pose generation, Apex support mode).",
            doi: None,
        });
    }
    entries
}

pub(crate) fn format(entries: &[Citation]) -> String {
    use std::fmt::Write as _;
    let mut text = String::from("Please cite\n");
    for (index, reference) in entries.iter().enumerate() {
        let _ = write!(text, "{}. {}", index + 1, reference.text);
        if let Some(doi) = reference.doi {
            let _ = write!(text, " https://doi.org/{doi}");
        }
        text.push('\n');
    }
    text
}
