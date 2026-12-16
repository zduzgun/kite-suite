//! Clean-room pure-Rust PDBQT preparation, AutoDock Vina (`v1.2.7`+, Apache-2.0) discovery,
//! single-ligand & batch docking execution, and output parsing.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, UNIX_EPOCH};

use kite_proto::{
    ApexCitation, ApexPipeline, ApexRunArtifacts, BatchDockingReport, BatchDockingSpec,
    BatchItemStatus, BatchJobStatus, BatchLigandResult, BatchProgressEvent, DiscoveredApexBinary,
    DockingJobResult, DockingJobSpec, DockingPoseRow, DockingProgressEvent, GridBox,
    InteractionKind, ScoreBreakdown, ScoringFunction,
};

use super::batch::{
    failed_item_result, finalize_batch_results, shift_ligand_to_box_center, skipped_item_result,
};
use super::external::{
    clean_display_path, configure_kite_command, infer_kekule_bond_orders_from_3d,
    run_command_with_timeout, write_ligand_kekule_sdf, TempDirGuard,
};
use super::prep::{
    covalent_radius, prepare_batch_ligand_inputs_from_snapshot, PreppedAtom, PreppedDockingInputs,
    PreppedReceptorSnapshot,
};
use crate::formats::kekulize_bond_orders;
use crate::registry::{LoadedReceptorBundle, StoredLigand};
use crate::{analyze_interactions_on_parsed, fnv1a32, CoreError, ParsedAtom, ParsedComplex, StudioCore};

#[derive(Clone, Debug)]
struct CachedVinaProbe {
    modified_nanos: u128,
    version: Option<String>,
}

static VINA_PROBE_CACHE: OnceLock<Mutex<BTreeMap<PathBuf, CachedVinaProbe>>> = OnceLock::new();

#[derive(Clone, Debug)]
pub(crate) struct ResolvedVinaBinary {
    pub path: PathBuf,
    pub version: String,
}

#[derive(Clone, Debug)]
pub struct GeneratedLigandPdbqt {
    pub pdbqt_text: String,
    pub heavy_index_order: Vec<usize>,
    pub active_torsions: usize,
    pub unsupported_elements: Vec<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct ParsedVinaPose {
    pub affinity_kcal: f32,
    pub rmsd_lb: f32,
    pub rmsd_ub: f32,
    pub coords_centered: Vec<f32>,
}

fn binary_modified_nanos(path: &Path) -> u128 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn expand_vina_binary_candidate(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    if !path.is_dir() {
        return None;
    }
    let names: &[&str] = if cfg!(windows) {
        &["vina.exe", "vina_1.2.7_win.exe", "vina"]
    } else if cfg!(target_os = "macos") {
        &["vina", "vina_1.2.7_mac_aarch64", "vina_1.2.7_mac_x86_64"]
    } else {
        &["vina", "vina_1.2.7_linux_x86_64", "vina_1.2.7_linux_aarch64"]
    };
    for name in names {
        let direct = path.join(name);
        if direct.is_file() {
            return Some(direct);
        }
    }
    for sub in ["bin", "resources/bin"] {
        let dir = path.join(sub);
        if dir.is_dir() {
            for name in names {
                let nested = dir.join(name);
                if nested.is_file() {
                    return Some(nested);
                }
            }
        }
    }
    None
}

fn find_vina_in_path_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(path_os) = std::env::var_os("PATH") else {
        return out;
    };
    let names: &[&str] = if cfg!(windows) {
        &["vina.exe", "vina_1.2.7_win.exe", "vina"]
    } else {
        &["vina"]
    };
    for dir in std::env::split_paths(&path_os) {
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                out.push(cand);
            }
        }
    }
    out
}

fn probe_vina_version(path: &Path) -> Option<String> {
    let mtime = binary_modified_nanos(path);
    let cache = VINA_PROBE_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            if hit.modified_nanos == mtime {
                return hit.version.clone();
            }
        }
    }

    let version = run_command_with_timeout(path, &["--version".to_string()], None, 5)
        .ok()
        .filter(|o| o.success)
        .and_then(|o| {
            let text = String::from_utf8_lossy(&o.stdout);
            let line = text.lines().next().map(str::trim).unwrap_or("");
            (!line.is_empty()).then(|| line.to_string())
        });

    if let Ok(mut guard) = cache.lock() {
        guard.insert(
            key,
            CachedVinaProbe {
                modified_nanos: mtime,
                version: version.clone(),
            },
        );
    }

    version
}

/// Discovers bundled or system-installed AutoDock Vina binaries.
pub fn discover_vina_binaries(bundled_bin_dir: Option<&Path>) -> Vec<DiscoveredApexBinary> {
    let mut candidates: Vec<(PathBuf, &'static str)> = Vec::new();

    if let Ok(env_val) = std::env::var("VINA_BIN_PATH") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            candidates.push((PathBuf::from(trimmed), "VINA_BIN_PATH"));
        }
    }

    if let Some(bdir) = bundled_bin_dir {
        candidates.push((bdir.to_path_buf(), "bundled_resource_bin"));
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push((dir.to_path_buf(), "bundled_exe_dir"));
            candidates.push((dir.join("bin"), "bundled_bin_dir"));
            candidates.push((dir.join("resources").join("bin"), "bundled_resources_bin"));
            for anc in dir.ancestors().take(4) {
                candidates.push((
                    anc.join("apps")
                        .join("shell-tauri")
                        .join("src-tauri")
                        .join("resources")
                        .join("bin"),
                    "workspace_bundled_bin",
                ));
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        candidates.push((
            cwd.join("apps")
                .join("shell-tauri")
                .join("src-tauri")
                .join("resources")
                .join("bin"),
            "workspace_bundled_bin",
        ));
        if cfg!(debug_assertions) || std::env::var_os("KITE_ALLOW_CWD_BIN").is_some() {
            candidates.push((cwd.join("bin"), "workspace_bin_dir"));
        }
    }

    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                candidates.push((PathBuf::from(trimmed).join("KITE").join("bin"), "user_local_bin"));
            }
        }
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let trimmed = profile.trim();
            if !trimmed.is_empty() {
                candidates.push((PathBuf::from(trimmed).join(".kite").join("bin"), "user_home_bin"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                let hp = PathBuf::from(trimmed);
                candidates.push((hp.join(".kite").join("bin"), "user_home_bin"));
                candidates.push((hp.join(".local").join("bin"), "user_local_bin"));
            }
        }
        candidates.push((PathBuf::from("/usr/local/bin"), "system_local_bin"));
        candidates.push((PathBuf::from("/usr/bin"), "system_bin"));
    }

    for pc in find_vina_in_path_candidates() {
        candidates.push((pc, "PATH"));
    }

    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut discovered = Vec::new();
    for (raw_path, source) in candidates {
        let Some(path) = expand_vina_binary_candidate(&raw_path) else {
            continue;
        };
        let norm_key = path
            .canonicalize()
            .unwrap_or_else(|_| path.clone())
            .display()
            .to_string()
            .to_ascii_lowercase();
        if !seen.insert(norm_key) {
            continue;
        }
        let version = probe_vina_version(&path);
        discovered.push(DiscoveredApexBinary {
            path: clean_display_path(&path),
            version,
            source: source.to_string(),
            ..Default::default()
        });
    }

    discovered
}

pub(crate) fn resolve_vina_binary(
    explicit_path: Option<&str>,
    bundled_bin_dir: Option<&Path>,
) -> Result<ResolvedVinaBinary, CoreError> {
    if let Some(raw) = explicit_path.map(str::trim).filter(|s| !s.is_empty()) {
        let p = expand_vina_binary_candidate(Path::new(raw)).ok_or_else(|| {
            CoreError::UnavailableKiteBinary(format!(
                "configured AutoDock Vina binary path does not resolve to an executable file: {raw}"
            ))
        })?;
        let ver = probe_vina_version(&p).unwrap_or_else(|| "AutoDock Vina".to_string());
        return Ok(ResolvedVinaBinary { path: p, version: ver });
    }

    if let Ok(env_val) = std::env::var("VINA_BIN_PATH") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            let p = expand_vina_binary_candidate(Path::new(trimmed)).ok_or_else(|| {
                CoreError::UnavailableKiteBinary(format!(
                    "VINA_BIN_PATH points to missing binary: {trimmed}"
                ))
            })?;
            let ver = probe_vina_version(&p).unwrap_or_else(|| "AutoDock Vina".to_string());
            return Ok(ResolvedVinaBinary { path: p, version: ver });
        }
    }

    if let Some(first) = discover_vina_binaries(bundled_bin_dir).into_iter().next() {
        let p = PathBuf::from(&first.path);
        let ver = first
            .version
            .or_else(|| probe_vina_version(&p))
            .unwrap_or_else(|| "AutoDock Vina".to_string());
        return Ok(ResolvedVinaBinary { path: p, version: ver });
    }

    Err(CoreError::UnavailableKiteBinary(
        "No AutoDock Vina (`vina`) executable found. Run `npm run fetch:vina`, set VINA_BIN_PATH, or configure the Vina binary path in KITE Studio.".to_string(),
    ))
}

pub(crate) fn try_ad4_titlecase_element(elem_upper: &str) -> Option<&'static str> {
    match elem_upper {
        "C" => Some("C"),
        "N" => Some("N"),
        "O" => Some("O"),
        "S" => Some("S"),
        "P" => Some("P"),
        "H" | "D" => Some("H"),
        "F" => Some("F"),
        "CL" => Some("Cl"),
        "BR" => Some("Br"),
        "I" => Some("I"),
        "ZN" => Some("Zn"),
        "MG" => Some("Mg"),
        "FE" => Some("Fe"),
        "CA" => Some("Ca"),
        "MN" => Some("Mn"),
        "CU" => Some("Cu"),
        "NA" => Some("Na"),
        "K" => Some("K"),
        "B" => Some("B"),
        "SI" => Some("Si"),
        "SE" => Some("Se"),
        "CO" => Some("Co"),
        "NI" => Some("Ni"),
        "AS" => Some("As"),
        "CD" => Some("Cd"),
        "HG" => Some("Hg"),
        "PT" => Some("Pt"),
        "AU" => Some("Au"),
        "PB" => Some("Pb"),
        "LI" => Some("Li"),
        "AL" => Some("Al"),
        "SR" => Some("Sr"),
        "BA" => Some("Ba"),
        "SN" => Some("Sn"),
        "SB" => Some("Sb"),
        "TE" => Some("Te"),
        _ => None,
    }
}

fn vina_receptor_ad4_type(atom: &PreppedAtom) -> Result<&'static str, String> {
    let up = atom.elem.trim().to_ascii_uppercase();
    if atom.is_metal {
        return try_ad4_titlecase_element(&up).ok_or(up);
    }
    let res = atom.res_name.as_str();
    let aname = atom.atom_name.as_str();
    match up.as_str() {
        "C" => {
            if matches!(res, "PHE" | "TYR" | "TRP" | "HIS")
                && !matches!(aname, "CA" | "C" | "CB")
            {
                Ok("A")
            } else {
                Ok("C")
            }
        }
        "O" => Ok("OA"),
        "N" => {
            // Amide / positively charged / non-acceptor donor nitrogens -> N;
            // acceptor-capable ring N (e.g. deprotonated His or cofactor N) -> NA.
            if aname == "N"
                || matches!(res, "ARG" | "LYS")
                || (res == "ASN" && aname == "ND2")
                || (res == "GLN" && aname == "NE2")
                || (res == "TRP" && aname == "NE1")
                || (res == "HIS" && matches!(aname, "ND1" | "NE2") && !atom.is_acceptor)
            {
                Ok("N")
            } else {
                Ok("NA")
            }
        }
        "S" => {
            if matches!(res, "MET" | "CYS") || atom.is_donor || atom.is_acceptor {
                Ok("SA")
            } else {
                Ok("S")
            }
        }
        _ => try_ad4_titlecase_element(&up).ok_or(up),
    }
}

fn polar_h_bond_length(elem_upper: &str) -> f64 {
    match elem_upper {
        "O" => 0.97,
        "S" => 1.34,
        _ => 1.01,
    }
}

fn normalized_polar_h_dir(
    origin: [f64; 3],
    neighbors: &[[f64; 3]],
    preferred_dir: Option<[f64; 3]>,
) -> [f64; 3] {
    if let Some(pref) = preferred_dir {
        let l2 = pref[0] * pref[0] + pref[1] * pref[1] + pref[2] * pref[2];
        if l2 > 1e-8 {
            let inv = 1.0 / l2.sqrt();
            return [pref[0] * inv, pref[1] * inv, pref[2] * inv];
        }
    }
    if neighbors.is_empty() {
        return [0.0, 0.0, 1.0];
    }
    let mut sum = [0.0_f64; 3];
    for nb in neighbors {
        let dx = origin[0] - nb[0];
        let dy = origin[1] - nb[1];
        let dz = origin[2] - nb[2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        if d > 1e-6 {
            sum[0] += dx / d;
            sum[1] += dy / d;
            sum[2] += dz / d;
        }
    }
    let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
    if len > 1e-5 {
        return [sum[0] / len, sum[1] / len, sum[2] / len];
    }
    // Nearly collinear opposite neighbors (sp/planar degeneracy): pick an orthogonal axis
    let v = [
        neighbors[0][0] - origin[0],
        neighbors[0][1] - origin[1],
        neighbors[0][2] - origin[2],
    ];
    let trial = if v[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let cx = v[1] * trial[2] - v[2] * trial[1];
    let cy = v[2] * trial[0] - v[0] * trial[2];
    let cz = v[0] * trial[1] - v[1] * trial[0];
    let clen = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-6);
    [cx / clen, cy / clen, cz / clen]
}

struct PdbqtAtomLine<'a> {
    rec: &'a str,
    serial: usize,
    atom_name: &'a str,
    res_name: &'a str,
    chain: char,
    res_seq: i32,
    ins_code: char,
    xyz: [f64; 3],
    charge: f64,
    ad_type: &'a str,
}

fn format_pdbqt_atom_line(p: PdbqtAtomLine<'_>) -> String {
    let wrapped_serial = ((p.serial - 1) % 99_999) + 1;
    let name_field = if p.atom_name.len() >= 4 {
        format!("{:<4.4}", p.atom_name)
    } else {
        format!(" {:<3}", p.atom_name)
    };
    let clamped_q = p.charge.clamp(-9.999, 9.999);
    format!(
        "{:<6}{wrapped_serial:>5} {name_field} {:>3} {}{:>4}{}   {:8.3}{:8.3}{:8.3}  1.00  0.00    {clamped_q:+6.3} {:<2}",
        p.rec,
        p.res_name,
        p.chain,
        p.res_seq,
        p.ins_code,
        p.xyz[0],
        p.xyz[1],
        p.xyz[2],
        p.ad_type,
    )
}

/// Writes a clean-room AutoDock Vina receptor `.pdbqt` including polar hydrogens (`HD`)
/// on heavy receptor donors so Vina detects H-bond donor terms accurately.
pub fn write_vina_receptor_pdbqt(
    path: &Path,
    inputs: &PreppedDockingInputs,
    centroid: [f64; 3],
) -> Result<(), CoreError> {
    // Spatial hash cell size 2.0 A -> O(N) covalent-neighbor lookup for polar H placement.
    const CELL_A: f64 = 2.0;
    let cell_of = |p: &PreppedAtom| -> (i32, i32, i32) {
        (
            (p.x / CELL_A).floor() as i32,
            (p.y / CELL_A).floor() as i32,
            (p.z / CELL_A).floor() as i32,
        )
    };
    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> =
        HashMap::with_capacity(inputs.receptor_atoms.len());
    for (idx, a) in inputs.receptor_atoms.iter().enumerate() {
        if a.is_metal {
            continue;
        }
        grid.entry(cell_of(a)).or_default().push(idx);
    }

    let mut out = String::with_capacity(inputs.receptor_atoms.len() * 100 + 32);
    let mut serial = 1usize;

    for (idx, atom) in inputs.receptor_atoms.iter().enumerate() {
        let rec = if atom.is_metal || atom.res_name == "HOH" {
            "HETATM"
        } else {
            "ATOM  "
        };
        let chain = atom.residue_key.0.chars().next().unwrap_or('A');
        let ins = atom.residue_key.2;
        let ad_type = vina_receptor_ad4_type(atom).map_err(|bad_elem| CoreError::InvalidDockingConfig {
            field: "receptor".to_string(),
            reason: format!(
                "Unsupported AD4 receptor element '{}' at {}:{}.{} ({}) — silent fallback typing is disabled",
                bad_elem, atom.residue_key.0, atom.residue_key.1, atom.atom_name, atom.res_name
            ),
        })?;
        let xyz = [
            atom.x + centroid[0],
            atom.y + centroid[1],
            atom.z + centroid[2],
        ];
        out.push_str(&format_pdbqt_atom_line(PdbqtAtomLine {
            rec,
            serial,
            atom_name: &atom.atom_name,
            res_name: &atom.res_name,
            chain,
            res_seq: atom.residue_key.1,
            ins_code: ins,
            xyz,
            charge: atom.charge,
            ad_type,
        }));
        out.push('\n');
        serial += 1;

        if !atom.is_metal && atom.is_donor && matches!(atom.elem.as_str(), "N" | "O" | "S") {
            let (cx, cy, cz) = cell_of(atom);
            let mut nbs = Vec::new();
            let origin = [atom.x, atom.y, atom.z];
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &nb_idx in bucket {
                                if nb_idx == idx {
                                    continue;
                                }
                                let nb = &inputs.receptor_atoms[nb_idx];
                                let vx = nb.x - origin[0];
                                let vy = nb.y - origin[1];
                                let vz = nb.z - origin[2];
                                let d2 = vx * vx + vy * vy + vz * vz;
                                if (0.16..=3.61).contains(&d2) {
                                    nbs.push([nb.x, nb.y, nb.z]);
                                }
                            }
                        }
                    }
                }
            }
            let dir = normalized_polar_h_dir(origin, &nbs, None);
            let bl = polar_h_bond_length(&atom.elem);
            let h_xyz = [
                xyz[0] + dir[0] * bl,
                xyz[1] + dir[1] * bl,
                xyz[2] + dir[2] * bl,
            ];
            out.push_str(&format_pdbqt_atom_line(PdbqtAtomLine {
                rec,
                serial,
                atom_name: "HD",
                res_name: &atom.res_name,
                chain,
                res_seq: atom.residue_key.1,
                ins_code: ins,
                xyz: h_xyz,
                charge: 0.200,
                ad_type: "HD",
            }));
            out.push('\n');
            serial += 1;
        }
    }

    out.push_str("END\n");
    fs::write(path, out).map_err(|source| CoreError::Io {
        path: path.display().to_string(),
        source,
    })
}

fn is_edge_in_cycle(n: usize, adj: &[Vec<usize>], u: usize, v: usize) -> bool {
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    visited[u] = true;
    q.push_back(u);
    while let Some(curr) = q.pop_front() {
        if curr == v {
            return true;
        }
        for &nb in &adj[curr] {
            if (curr == u && nb == v) || (curr == v && nb == u) {
                continue;
            }
            if !visited[nb] {
                visited[nb] = true;
                q.push_back(nb);
            }
        }
    }
    false
}

fn collect_small_rings(n: usize, adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut ring_sigs: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut rings = Vec::new();
    let mut path = Vec::with_capacity(6);
    let mut in_path = vec![false; n];

    fn dfs(
        start: usize,
        curr: usize,
        adj: &[Vec<usize>],
        path: &mut Vec<usize>,
        in_path: &mut [bool],
        ring_sigs: &mut BTreeSet<Vec<usize>>,
        rings: &mut Vec<Vec<usize>>,
    ) {
        if path.len() > 6 {
            return;
        }
        for &nb in &adj[curr] {
            if nb == start && path.len() >= 5 {
                let mut sorted = path.clone();
                sorted.sort_unstable();
                if ring_sigs.insert(sorted) {
                    rings.push(path.clone());
                }
            } else if !in_path[nb] && nb > start && path.len() < 6 {
                in_path[nb] = true;
                path.push(nb);
                dfs(start, nb, adj, path, in_path, ring_sigs, rings);
                path.pop();
                in_path[nb] = false;
            }
        }
    }

    for start in 0..n {
        if adj[start].len() < 2 {
            continue;
        }
        in_path[start] = true;
        path.push(start);
        dfs(start, start, adj, &mut path, &mut in_path, &mut ring_sigs, &mut rings);
        path.pop();
        in_path[start] = false;
    }

    rings
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn ring_is_aromatic_planar(
    ring: &[usize],
    atoms: &[ParsedAtom],
    adj: &[Vec<usize>],
    bond_orders_map: &BTreeMap<(usize, usize), u8>,
) -> bool {
    if ring.len() < 5 || ring.len() > 6 {
        return false;
    }
    let mut double_bonds_in_ring = 0usize;
    let mut all_aromatic_len = true;
    let k = ring.len();
    for i in 0..k {
        let u = ring[i];
        let elem = atoms[u].elem.as_str();
        if !matches!(elem, "C" | "N" | "O" | "S") {
            return false;
        }
        if elem == "C" && adj[u].len() > 3 {
            return false;
        }
        let v = ring[(i + 1) % k];
        let key = if u < v { (u, v) } else { (v, u) };
        if bond_orders_map.get(&key).copied().unwrap_or(1) >= 2 {
            double_bonds_in_ring += 1;
        }
        let dx = f64::from(atoms[u].x - atoms[v].x);
        let dy = f64::from(atoms[u].y - atoms[v].y);
        let dz = f64::from(atoms[u].z - atoms[v].z);
        let d = (dx * dx + dy * dy + dz * dz).sqrt();
        let max_arom = if matches!((elem, atoms[v].elem.as_str()), ("S", _) | (_, "S")) {
            1.78
        } else {
            1.46
        };
        if d > max_arom {
            all_aromatic_len = false;
        }
    }

    // Check 3D planarity via average triangle normal across consecutive ring edges.
    let pts: Vec<[f64; 3]> = ring
        .iter()
        .map(|&i| [f64::from(atoms[i].x), f64::from(atoms[i].y), f64::from(atoms[i].z)])
        .collect();
    let mut c = [0.0; 3];
    for p in &pts {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    c[0] /= k as f64;
    c[1] /= k as f64;
    c[2] /= k as f64;

    let mut norm = [0.0; 3];
    for i in 0..k {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % k];
        let r0 = [p0[0] - c[0], p0[1] - c[1], p0[2] - c[2]];
        let r1 = [p1[0] - c[0], p1[1] - c[1], p1[2] - c[2]];
        let n_i = cross3(r0, r1);
        norm[0] += n_i[0];
        norm[1] += n_i[1];
        norm[2] += n_i[2];
    }
    let nlen = (norm[0] * norm[0] + norm[1] * norm[1] + norm[2] * norm[2]).sqrt();
    if nlen < 1e-6 {
        return false;
    }
    norm[0] /= nlen;
    norm[1] /= nlen;
    norm[2] /= nlen;

    let max_dev = pts
        .iter()
        .map(|p| {
            ((p[0] - c[0]) * norm[0] + (p[1] - c[1]) * norm[1] + (p[2] - c[2]) * norm[2]).abs()
        })
        .fold(0.0_f64, f64::max);

    let min_double = if k == 6 { 2 } else { 1 };
    max_dev <= 0.10 && (double_bonds_in_ring >= min_double || all_aromatic_len)
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

fn bond_pair_key(u: usize, v: usize) -> (usize, usize) {
    if u < v { (u, v) } else { (v, u) }
}

/// Input descriptor for building a clean-room AutoDock Vina ligand `.pdbqt`.
pub struct VinaLigandPdbqtInput<'a> {
    pub mol_name: &'a str,
    pub atoms: &'a [ParsedAtom],
    pub prepped_atoms: &'a [PreppedAtom],
    pub bonds: &'a [(usize, usize)],
    pub explicit_orders: Option<&'a [u8]>,
    pub explicit_h: &'a [[f64; 3]],
    pub allow_torsions: bool,
    pub centroid: [f64; 3],
}

/// Builds an AutoDock Vina `.pdbqt` for a ligand with AD4 atom types, synthesized polar `HD` atoms,
/// and a strictly nested `ROOT`/`ENDROOT`/`BRANCH`/`ENDBRANCH` torsion tree + heavy-atom permutation map.
pub fn build_vina_ligand_pdbqt(input: VinaLigandPdbqtInput<'_>) -> GeneratedLigandPdbqt {
    let VinaLigandPdbqtInput {
        mol_name,
        atoms,
        prepped_atoms,
        bonds,
        explicit_orders,
        explicit_h,
        allow_torsions,
        centroid,
    } = input;
    let n = atoms.len();
    if n == 0 {
        return GeneratedLigandPdbqt {
            pdbqt_text: "ROOT\nENDROOT\nTORSDOF 0\n".to_string(),
            heavy_index_order: Vec::new(),
            active_torsions: 0,
            unsupported_elements: Vec::new(),
        };
    }

    let orders = match explicit_orders {
        Some(raw) if raw.len() == bonds.len() && !raw.is_empty() => {
            kekulize_bond_orders(atoms, bonds, raw)
        }
        _ => infer_kekule_bond_orders_from_3d(atoms, bonds),
    };

    let mut adj = vec![Vec::<usize>::new(); n];
    let mut bond_order_map: BTreeMap<(usize, usize), u8> = BTreeMap::new();
    let mut bond_order_sum = vec![0u32; n];
    for (bi, &(u, v)) in bonds.iter().enumerate() {
        if u < n && v < n && u != v {
            let ord = orders.get(bi).copied().unwrap_or(1).max(1);
            if bond_order_map.insert(bond_pair_key(u, v), ord).is_none() {
                adj[u].push(v);
                adj[v].push(u);
                bond_order_sum[u] += u32::from(ord);
                bond_order_sum[v] += u32::from(ord);
            }
        }
    }

    // Detect aromatic rings & carbonyl carbons.
    let small_rings = collect_small_rings(n, &adj);
    let mut in_aromatic_ring = vec![false; n];
    let mut in_aromatic_6ring = vec![false; n];
    for ring in &small_rings {
        if ring_is_aromatic_planar(ring, atoms, &adj, &bond_order_map) {
            for &idx in ring {
                in_aromatic_ring[idx] = true;
                if ring.len() == 6 {
                    in_aromatic_6ring[idx] = true;
                }
            }
        }
    }

    let mut is_carbonyl_c = vec![false; n];
    for i in 0..n {
        if atoms[i].elem == "C" {
            for &nb in &adj[i] {
                if atoms[nb].elem == "O"
                    && bond_order_map
                        .get(&bond_pair_key(i, nb))
                        .copied()
                        .unwrap_or(1)
                        >= 2
                {
                    is_carbonyl_c[i] = true;
                    break;
                }
            }
        }
    }

    // Map any explicit ligand H atoms nearest to their parent heavy atom (within 1.30 A).
    let mut explicit_h_for_atom: Vec<Vec<[f64; 3]>> = vec![Vec::new(); n];
    for &hp in explicit_h {
        let mut best = None;
        let mut best_d2 = 1.30 * 1.30;
        for (i, a) in atoms.iter().enumerate() {
            let dx = hp[0] - f64::from(a.x);
            let dy = hp[1] - f64::from(a.y);
            let dz = hp[2] - f64::from(a.z);
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best = Some(i);
            }
        }
        if let Some(idx) = best {
            explicit_h_for_atom[idx].push(hp);
        }
    }

    // Assign AD4 types and determine true polar hydrogens per heavy atom using Kekule bond valence.
    let mut ad_types = Vec::with_capacity(n);
    let mut charges = Vec::with_capacity(n);
    let mut polar_h_counts = vec![0usize; n];
    let mut unsupported_elems: BTreeSet<String> = BTreeSet::new();

    for i in 0..n {
        let elem = atoms[i].elem.as_str();
        let charge = prepped_atoms.get(i).map(|p| p.charge).unwrap_or(0.0);
        charges.push(charge);

        let attached_explicit_h = explicit_h_for_atom[i].len();
        let val = bond_order_sum[i];

        let is_bonded_carbonyl_c = adj[i].iter().any(|&nb| is_carbonyl_c[nb]);
        let h_needed = match elem {
            "N" => {
                if attached_explicit_h > 0 {
                    attached_explicit_h
                } else if (in_aromatic_6ring[i] && adj[i].len() == 2)
                    || (!explicit_h.is_empty() && adj[i].len() == 4)
                {
                    0
                } else {
                    3usize.saturating_sub(val as usize).min(2)
                }
            }
            "O" => usize::from(
                attached_explicit_h > 0
                    || (explicit_h.is_empty() && val <= 1 && charge > -0.42),
            ),
            "S" => usize::from(attached_explicit_h > 0 || (explicit_h.is_empty() && val <= 1)),
            _ => 0,
        };
        polar_h_counts[i] = h_needed;

        let ad = match elem {
            "C" => {
                if in_aromatic_ring[i] {
                    "A"
                } else {
                    "C"
                }
            }
            "O" => "OA",
            "N" => {
                if adj[i].len() >= 4
                    || is_bonded_carbonyl_c
                    || (in_aromatic_ring[i] && h_needed > 0)
                {
                    "N"
                } else {
                    "NA"
                }
            }
            "S" => {
                if adj[i].len() <= 2 {
                    "SA"
                } else {
                    "S"
                }
            }
            other => match try_ad4_titlecase_element(other) {
                Some(t) => t,
                None => {
                    unsupported_elems.insert(if other.is_empty() {
                        "EMPTY".to_string()
                    } else {
                        other.to_string()
                    });
                    "UNSUPPORTED"
                }
            },
        };
        ad_types.push(ad);
    }
    if !unsupported_elems.is_empty() {
        return GeneratedLigandPdbqt {
            pdbqt_text: String::new(),
            heavy_index_order: Vec::new(),
            active_torsions: 0,
            unsupported_elements: unsupported_elems.into_iter().collect(),
        };
    }

    // Identify rotatable single bonds (bridge, non-terminal, single bond, not rigid amide/carbonyl).
    let mut rotatable_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    if allow_torsions && n >= 4 {
        for &(u_raw, v_raw) in bonds {
            if u_raw >= n || v_raw >= n || u_raw == v_raw {
                continue;
            }
            let (u, v) = bond_pair_key(u_raw, v_raw);
            if rotatable_pairs.contains(&(u, v)) {
                continue;
            }
            if adj[u].len() < 2 || adj[v].len() < 2 {
                continue;
            }
            let ord = bond_order_map.get(&(u, v)).copied().unwrap_or(1);
            if ord >= 2 {
                continue;
            }
            let ea = atoms[u].elem.as_str();
            let eb = atoms[v].elem.as_str();
            if (is_carbonyl_c[u] && eb == "N") || (is_carbonyl_c[v] && ea == "N") {
                continue;
            }
            // Distance guard for partial double bonds when SDF had incomplete bond orders
            let dx = f64::from(atoms[u].x - atoms[v].x);
            let dy = f64::from(atoms[u].y - atoms[v].y);
            let dz = f64::from(atoms[u].z - atoms[v].z);
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            let expected_single = covalent_radius(ea) + covalent_radius(eb);
            if matches!((ea, eb), ("C", "N") | ("N", "C")) && d < 1.37 {
                continue;
            }
            if d < expected_single * 0.90 {
                continue;
            }
            if is_edge_in_cycle(n, &adj, u, v) {
                continue;
            }
            rotatable_pairs.insert((u, v));
        }
    }

    // Contract all non-rotatable edges into rigid components.
    let mut dsu = DisjointSet::new(n);
    for &(u, v) in bond_order_map.keys() {
        if !rotatable_pairs.contains(&(u, v)) {
            dsu.union(u, v);
        }
    }

    let mut comp_atoms_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let rep = dsu.find(i);
        comp_atoms_map.entry(rep).or_default().push(i);
    }

    // Compute ligand center of mass and select root component closest to COM with highest connectivity.
    let mut com = [0.0_f64; 3];
    for a in atoms {
        com[0] += f64::from(a.x);
        com[1] += f64::from(a.y);
        com[2] += f64::from(a.z);
    }
    com[0] /= n as f64;
    com[1] /= n as f64;
    com[2] /= n as f64;

    // Group connected components (rotatable trees can have extra disconnected fragments if malformed).
    let mut mol_dsu = DisjointSet::new(n);
    for &(u, v) in bond_order_map.keys() {
        mol_dsu.union(u, v);
    }
    let mut mol_sizes: BTreeMap<usize, usize> = BTreeMap::new();
    for i in 0..n {
        *mol_sizes.entry(mol_dsu.find(i)).or_insert(0) += 1;
    }
    let primary_mol_rep = mol_sizes
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(rep, _)| rep)
        .unwrap_or(0);

    let root_atom = (0..n)
        .filter(|&i| mol_dsu.find(i) == primary_mol_rep)
        .min_by(|&a, &b| {
            let ca_sz = comp_atoms_map.get(&dsu.find(a)).map(|v| v.len()).unwrap_or(1);
            let cb_sz = comp_atoms_map.get(&dsu.find(b)).map(|v| v.len()).unwrap_or(1);
            let da = (f64::from(atoms[a].x) - com[0]).powi(2)
                + (f64::from(atoms[a].y) - com[1]).powi(2)
                + (f64::from(atoms[a].z) - com[2]).powi(2);
            let db = (f64::from(atoms[b].x) - com[0]).powi(2)
                + (f64::from(atoms[b].y) - com[1]).powi(2)
                + (f64::from(atoms[b].z) - com[2]).powi(2);
            cb_sz
                .cmp(&ca_sz)
                .then_with(|| adj[b].len().cmp(&adj[a].len()))
                .then_with(|| da.total_cmp(&db))
        })
        .unwrap_or(0);
    let root_comp = dsu.find(root_atom);

    // Build tree adjacency between rigid components along rotatable bridges.
    // Key: comp_rep -> list of (my_atom, child_comp_rep, child_atom)
    let mut comp_edges: BTreeMap<usize, Vec<(usize, usize, usize)>> = BTreeMap::new();
    for &(u, v) in &rotatable_pairs {
        let cu = dsu.find(u);
        let cv = dsu.find(v);
        if cu != cv {
            comp_edges.entry(cu).or_default().push((u, cv, v));
            comp_edges.entry(cv).or_default().push((v, cu, u));
        }
    }

    let clean_res = mol_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(3)
        .collect::<String>()
        .to_ascii_uppercase();
    let res_label = if clean_res.is_empty() {
        "LIG".to_string()
    } else {
        clean_res
    };

    let mut out = String::with_capacity(n * 120 + 128);
    let _ = std::fmt::Write::write_str(
        &mut out,
        &format!(
            "REMARK  Name = {}\n",
            if mol_name.trim().is_empty() {
                "LIG"
            } else {
                mol_name.trim()
            }
        ),
    );

    struct EmitCtx<'a> {
        atoms: &'a [ParsedAtom],
        adj: &'a [Vec<usize>],
        charges: &'a [f64],
        ad_types: &'a [&'static str],
        polar_h_counts: &'a [usize],
        explicit_h_for_atom: &'a [Vec<[f64; 3]>],
        res_label: &'a str,
        centroid: [f64; 3],
        comp_atoms_map: &'a BTreeMap<usize, Vec<usize>>,
        comp_edges: &'a BTreeMap<usize, Vec<(usize, usize, usize)>>,
        out: String,
        next_serial: usize,
        orig_to_serial: Vec<usize>,
        heavy_index_order: Vec<usize>,
        visited_comps: BTreeSet<usize>,
        active_torsions: usize,
    }

    fn emit_heavy_atom_and_hd(ctx: &mut EmitCtx<'_>, orig_idx: usize) {
        let atom = &ctx.atoms[orig_idx];
        let serial = ctx.next_serial;
        ctx.next_serial += 1;
        ctx.orig_to_serial[orig_idx] = serial;
        ctx.heavy_index_order.push(orig_idx);

        let aname = if atom.id.atom_name.trim().is_empty() {
            format!("{}{}", atom.elem, orig_idx + 1)
        } else {
            atom.id.atom_name.clone()
        };
        let xyz = [
            f64::from(atom.x) + ctx.centroid[0],
            f64::from(atom.y) + ctx.centroid[1],
            f64::from(atom.z) + ctx.centroid[2],
        ];
        ctx.out.push_str(&format_pdbqt_atom_line(PdbqtAtomLine {
            rec: "HETATM",
            serial,
            atom_name: &aname,
            res_name: ctx.res_label,
            chain: ' ',
            res_seq: 1,
            ins_code: ' ',
            xyz,
            charge: ctx.charges[orig_idx],
            ad_type: ctx.ad_types[orig_idx],
        }));
        ctx.out.push('\n');

        let h_count = ctx.polar_h_counts[orig_idx];
        if h_count > 0 {
            let origin = [f64::from(atom.x), f64::from(atom.y), f64::from(atom.z)];
            let nbs: Vec<[f64; 3]> = ctx.adj[orig_idx]
                .iter()
                .map(|&nb| {
                    [
                        f64::from(ctx.atoms[nb].x),
                        f64::from(ctx.atoms[nb].y),
                        f64::from(ctx.atoms[nb].z),
                    ]
                })
                .collect();
            let bl = polar_h_bond_length(atom.elem.as_str());
            let exp_hs = &ctx.explicit_h_for_atom[orig_idx];

            for hi in 0..h_count {
                let pref = exp_hs.get(hi).map(|hp| {
                    [hp[0] - origin[0], hp[1] - origin[1], hp[2] - origin[2]]
                });
                let mut dir = normalized_polar_h_dir(origin, &nbs, pref);
                if h_count == 2 && pref.is_none() {
                    // Fan two NH2 hydrogens symmetrically in plane perpendicular to a reference axis.
                    let ortho = if dir[0].abs() < 0.8 {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let t = cross3(dir, ortho);
                    let tl = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt().max(1e-6);
                    let sign = if hi == 0 { 0.866_025 } else { -0.866_025 };
                    let along = 0.5;
                    dir = [
                        dir[0] * along + (t[0] / tl) * sign,
                        dir[1] * along + (t[1] / tl) * sign,
                        dir[2] * along + (t[2] / tl) * sign,
                    ];
                }
                let h_xyz = [
                    xyz[0] + dir[0] * bl,
                    xyz[1] + dir[1] * bl,
                    xyz[2] + dir[2] * bl,
                ];
                let h_serial = ctx.next_serial;
                ctx.next_serial += 1;
                ctx.out.push_str(&format_pdbqt_atom_line(PdbqtAtomLine {
                    rec: "HETATM",
                    serial: h_serial,
                    atom_name: "HD",
                    res_name: ctx.res_label,
                    chain: ' ',
                    res_seq: 1,
                    ins_code: ' ',
                    xyz: h_xyz,
                    charge: 0.200,
                    ad_type: "HD",
                }));
                ctx.out.push('\n');
            }
        }
    }

    fn emit_branches_for_comp(ctx: &mut EmitCtx<'_>, comp_rep: usize) {
        let edges = ctx
            .comp_edges
            .get(&comp_rep)
            .cloned()
            .unwrap_or_default();
        for (parent_orig, child_comp, child_orig) in edges {
            if !ctx.visited_comps.insert(child_comp) {
                continue;
            }
            let s_parent = ctx.orig_to_serial[parent_orig];
            let s_child = ctx.next_serial;
            ctx.active_torsions += 1;
            ctx.out
                .push_str(&format!("BRANCH {s_parent} {s_child}\n"));

            // Child hinge atom MUST be emitted first so its serial matches s_child.
            emit_heavy_atom_and_hd(ctx, child_orig);
            if let Some(child_atoms) = ctx.comp_atoms_map.get(&child_comp).cloned() {
                for a in child_atoms {
                    if a != child_orig {
                        emit_heavy_atom_and_hd(ctx, a);
                    }
                }
            }
            emit_branches_for_comp(ctx, child_comp);
            ctx.out
                .push_str(&format!("ENDBRANCH {s_parent} {s_child}\n"));
        }
    }

    let mut ctx = EmitCtx {
        atoms,
        adj: &adj,
        charges: &charges,
        ad_types: &ad_types,
        polar_h_counts: &polar_h_counts,
        explicit_h_for_atom: &explicit_h_for_atom,
        res_label: &res_label,
        centroid,
        comp_atoms_map: &comp_atoms_map,
        comp_edges: &comp_edges,
        out,
        next_serial: 1,
        orig_to_serial: vec![0; n],
        heavy_index_order: Vec::with_capacity(n),
        visited_comps: BTreeSet::new(),
        active_torsions: 0,
    };

    ctx.out.push_str("ROOT\n");
    ctx.visited_comps.insert(root_comp);
    if let Some(root_atoms) = comp_atoms_map.get(&root_comp).cloned() {
        // Emit root_atom first for determinism, then remaining atoms in root component.
        if root_atoms.contains(&root_atom) {
            emit_heavy_atom_and_hd(&mut ctx, root_atom);
        }
        for a in root_atoms {
            if a != root_atom {
                emit_heavy_atom_and_hd(&mut ctx, a);
            }
        }
    }
    // Include any disconnected extra fragments safely inside ROOT so zero heavy atoms are dropped.
    let mut disconnected_reps = Vec::new();
    for &comp_rep in comp_atoms_map.keys() {
        if comp_rep != root_comp
            && mol_dsu.find(comp_rep) != primary_mol_rep
            && ctx.visited_comps.insert(comp_rep)
        {
            disconnected_reps.push(comp_rep);
        }
    }
    for comp_rep in disconnected_reps {
        if let Some(extra) = comp_atoms_map.get(&comp_rep).cloned() {
            for a in extra {
                emit_heavy_atom_and_hd(&mut ctx, a);
            }
        }
    }
    ctx.out.push_str("ENDROOT\n");

    emit_branches_for_comp(&mut ctx, root_comp);

    debug_assert!(
        ctx.orig_to_serial.iter().all(|&s| s > 0),
        "all ligand heavy atoms must be emitted in PDBQT"
    );

    ctx.out
        .push_str(&format!("TORSDOF {}\n", ctx.active_torsions));

    GeneratedLigandPdbqt {
        pdbqt_text: ctx.out,
        heavy_index_order: ctx.heavy_index_order,
        active_torsions: ctx.active_torsions,
        unsupported_elements: Vec::new(),
    }
}

fn is_pdbqt_hydrogen_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    let ad_type = line
        .get(76..)
        .map(|s| s.get(..3).unwrap_or(s).trim())
        .unwrap_or("");
    if ad_type.eq_ignore_ascii_case("H") || ad_type.eq_ignore_ascii_case("HD") {
        return true;
    }
    if bytes.len() >= 16 {
        let name = line[12..16].trim().to_ascii_uppercase();
        if (name.starts_with('H')
            || (name.len() >= 2 && name.as_bytes()[0].is_ascii_digit() && name.as_bytes()[1] == b'H'))
            && (ad_type.is_empty() || ad_type.eq_ignore_ascii_case("D"))
        {
            return true;
        }
    }
    false
}

/// Parses multi-`MODEL` AutoDock Vina output `.pdbqt` coordinates and `REMARK VINA RESULT` lines,
/// un-permuting reordered heavy atoms back into canonical `0..expected_heavy` indexing.
pub(crate) fn parse_vina_output_pdbqt(
    pdbqt_text: &str,
    expected_heavy: usize,
    heavy_index_order: Option<&[usize]>,
    centroid: [f64; 3],
) -> Result<Vec<ParsedVinaPose>, CoreError> {
    let mut poses = Vec::new();
    let mut in_model = false;
    let mut affinity_kcal: Option<f32> = None;
    let mut rmsd_lb: f32 = 0.0;
    let mut rmsd_ub: f32 = 0.0;
    let mut raw_coords: Vec<[f32; 3]> = Vec::new();

    let flush_model = |poses: &mut Vec<ParsedVinaPose>,
                       affinity: Option<f32>,
                       rmsd_lb: f32,
                       rmsd_ub: f32,
                       raw: &[[f32; 3]]|
     -> Result<(), CoreError> {
        if raw.is_empty() {
            return Ok(());
        }
        if raw.len() != expected_heavy {
            return Err(CoreError::ExternalBinaryFailed {
                message: format!(
                    "Vina output PDBQT heavy atom count mismatch: expected {expected_heavy}, got {}",
                    raw.len()
                ),
                detail: None,
            });
        }
        let mut centered = vec![0.0_f32; expected_heavy * 3];
        match heavy_index_order {
            Some(order) if order.len() == expected_heavy => {
                for (pdbqt_idx, &[x, y, z]) in raw.iter().enumerate() {
                    let orig = order[pdbqt_idx];
                    centered[orig * 3] = x;
                    centered[orig * 3 + 1] = y;
                    centered[orig * 3 + 2] = z;
                }
            }
            _ => {
                for (idx, &[x, y, z]) in raw.iter().enumerate() {
                    centered[idx * 3] = x;
                    centered[idx * 3 + 1] = y;
                    centered[idx * 3 + 2] = z;
                }
            }
        }
        poses.push(ParsedVinaPose {
            affinity_kcal: affinity.unwrap_or(0.0),
            rmsd_lb,
            rmsd_ub,
            coords_centered: centered,
        });
        Ok(())
    };

    for line in pdbqt_text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("MODEL") {
            in_model = true;
            affinity_kcal = None;
            rmsd_lb = 0.0;
            rmsd_ub = 0.0;
            raw_coords.clear();
            continue;
        }
        if trimmed.starts_with("ENDMDL") {
            flush_model(&mut poses, affinity_kcal, rmsd_lb, rmsd_ub, &raw_coords)?;
            in_model = false;
            raw_coords.clear();
            continue;
        }
        if trimmed.starts_with("REMARK VINA RESULT:") {
            let rest = trimmed.trim_start_matches("REMARK VINA RESULT:").trim();
            let vals: Vec<f32> = rest
                .split_whitespace()
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if let Some(&aff) = vals.first() {
                affinity_kcal = Some(aff);
            }
            if let Some(&lb) = vals.get(1) {
                rmsd_lb = lb;
            }
            if let Some(&ub) = vals.get(2) {
                rmsd_ub = ub;
            }
            continue;
        }
        if trimmed.starts_with("ATOM") || trimmed.starts_with("HETATM") {
            if is_pdbqt_hydrogen_line(line) {
                continue;
            }
            if line.len() >= 54 {
                if let (Ok(x), Ok(y), Ok(z)) = (
                    line[30..38].trim().parse::<f64>(),
                    line[38..46].trim().parse::<f64>(),
                    line[46..54].trim().parse::<f64>(),
                ) {
                    raw_coords.push([
                        (x - centroid[0]) as f32,
                        (y - centroid[1]) as f32,
                        (z - centroid[2]) as f32,
                    ]);
                }
            }
        }
    }

    if in_model || (poses.is_empty() && !raw_coords.is_empty()) {
        flush_model(&mut poses, affinity_kcal, rmsd_lb, rmsd_ub, &raw_coords)?;
    }

    if poses.is_empty() {
        return Err(CoreError::ExternalBinaryFailed {
            message: "AutoDock Vina produced zero binding poses".to_string(),
            detail: None,
        });
    }

    Ok(poses)
}

fn vina_scoring_arg(sf: ScoringFunction) -> &'static str {
    match sf {
        ScoringFunction::Vinardo => "vinardo",
        _ => "vina",
    }
}

fn write_vina_config_txt(
    path: &Path,
    grid_box: &GridBox,
    scoring_arg: &str,
    exhaustiveness: u32,
    num_modes: u32,
    cpu: u32,
    seed: u64,
) -> Result<String, CoreError> {
    let mut text = format!(
        "center_x = {:.4}\ncenter_y = {:.4}\ncenter_z = {:.4}\nsize_x = {:.4}\nsize_y = {:.4}\nsize_z = {:.4}\nscoring = {scoring_arg}\nexhaustiveness = {exhaustiveness}\nnum_modes = {num_modes}\ncpu = {cpu}\n",
        grid_box.center[0],
        grid_box.center[1],
        grid_box.center[2],
        grid_box.size[0],
        grid_box.size[1],
        grid_box.size[2],
    );
    if seed > 0 {
        let clamped_seed = i32::try_from(seed).unwrap_or(i32::MAX);
        text.push_str(&format!("seed = {clamped_seed}\n"));
    }
    fs::write(path, &text).map_err(|source| CoreError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(text)
}

fn run_vina_subprocess_with_progress<F>(
    bin: &Path,
    args: &[String],
    timeout_secs: u64,
    started_at: Instant,
    mut on_progress: F,
) -> Result<(), CoreError>
where
    F: FnMut(DockingProgressEvent),
{
    let bin_str = bin.display().to_string();
    let mut cmd = configure_kite_command(bin, args, None);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| {
        if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::PermissionDenied) {
            CoreError::UnavailableKiteBinary(format!("failed to launch Vina binary {bin_str:?}: {e}"))
        } else {
            CoreError::ExternalBinaryFailed {
                message: format!("failed to execute Vina binary {bin_str:?}: {e}"),
                detail: None,
            }
        }
    })?;
    let mut job = crate::runtime::process::JobObjectGuard::new_kill_on_close().inspect(|g| {
        let _ = g.attach_child(&child);
    });

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let star_count = Arc::new(AtomicUsize::new(0));
    let star_count_reader = Arc::clone(&star_count);

    let out_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout_pipe {
            let mut chunk = [0u8; 256];
            loop {
                match r.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        let stars = chunk[..n].iter().filter(|&&b| b == b'*').count();
                        if stars > 0 {
                            star_count_reader.fetch_add(stars, Ordering::Relaxed);
                        }
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(1));
    let mut last_reported_pct = 10u8;
    let status = loop {
        let stars = star_count.load(Ordering::Relaxed);
        let pct = (10 + ((stars.min(51) * 82) / 51)) as u8;
        if pct > last_reported_pct {
            last_reported_pct = pct;
            on_progress(DockingProgressEvent {
                percent: pct,
                stage: "AutoDock Vina MC search".to_string(),
                elapsed_ms: started_at.elapsed().as_millis() as u64,
                detail: None,
            });
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    crate::runtime::process::kill_and_reap_child(&mut child);
                    drop(job.take());
                    let _ = out_handle.join();
                    let err_bytes = err_handle.join().unwrap_or_default();
                    let err_tail = String::from_utf8_lossy(&err_bytes).trim().to_string();
                    return Err(CoreError::ExternalBinaryFailed {
                        message: format!("AutoDock Vina timed out after {timeout_secs}s"),
                        detail: (!err_tail.is_empty()).then_some(err_tail),
                    });
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                crate::runtime::process::kill_and_reap_child(&mut child);
                drop(job.take());
                let _ = out_handle.join();
                let _ = err_handle.join();
                return Err(CoreError::ExternalBinaryFailed {
                    message: format!("failed waiting on AutoDock Vina: {e}"),
                    detail: None,
                });
            }
        }
    };

    drop(job.take());
    let stdout_bytes = out_handle.join().unwrap_or_default();
    let stderr_bytes = err_handle.join().unwrap_or_default();

    if !status.success() {
        let err_s = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
        let out_s = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
        let detail = match (err_s.is_empty(), out_s.is_empty()) {
            (false, _) => Some(err_s),
            (true, false) => Some(out_s),
            (true, true) => None,
        };
        return Err(CoreError::ExternalBinaryFailed {
            message: format!("AutoDock Vina exited with status {:?}", status.code()),
            detail,
        });
    }

    Ok(())
}

fn vina_citations(scoring_arg: &str) -> Vec<ApexCitation> {
    let mut cites = vec![
        ApexCitation {
            component: "AutoDock Vina 1.2.0".to_string(),
            doi: Some("10.1021/acs.jcim.1c00203".to_string()),
            text: "Eberhardt, J., Santos-Martins, D., Tillack, A. F., & Forli, S. (2021). AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings. J. Chem. Inf. Model., 61(8), 3891-3898.".to_string(),
        },
        ApexCitation {
            component: "AutoDock Vina 1.0".to_string(),
            doi: Some("10.1002/jcc.21334".to_string()),
            text: "Trott, O., & Olson, A. J. (2010). AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. J. Comput. Chem., 31(2), 455-461.".to_string(),
        },
    ];
    if scoring_arg == "vinardo" {
        cites.push(ApexCitation {
            component: "Vinardo Scoring Function".to_string(),
            doi: Some("10.1371/journal.pone.0155183".to_string()),
            text: "Quiroga, R., & Villarreal, M. A. (2016). Vinardo: A Scoring Function Based on Autodock Vina Improves Scoring, Docking, and Virtual Screening. PLoS ONE, 11(5), e0155183.".to_string(),
        });
    }
    cites
}

fn build_vina_multi_pose_sdf(
    temp_dir: &Path,
    mol_name: &str,
    complex: &ParsedComplex,
    ligand_bonds: &[(usize, usize)],
    explicit_orders: Option<&[u8]>,
    scoring_arg: &str,
    poses: &[DockingPoseRow],
) -> Result<String, CoreError> {
    let mut out = String::new();
    let scratch = temp_dir.join("pose_tmp.sdf");
    for pose in poses {
        write_ligand_kekule_sdf(
            &scratch,
            mol_name,
            &complex.ligand_atoms,
            ligand_bonds,
            explicit_orders,
            complex.centroid,
            Some(&pose.coords_centered),
        )?;
        let raw = fs::read_to_string(&scratch).map_err(|source| CoreError::Io {
            path: scratch.display().to_string(),
            source,
        })?;
        let trimmed = raw.trim_end().trim_end_matches("$$$$").trim_end();
        out.push_str(trimmed);
        out.push_str(&format!(
            "\n> <VINA_SCORE>\n{:.3}\n\n> <VINA_RMSD_LB>\n{:.3}\n\n> <VINA_RMSD_UB>\n{:.3}\n\n> <SOURCE_ENGINE>\n{scoring_arg}\n\n$$$$\n",
            pose.affinity_kcal, pose.rmsd_lb, pose.rmsd_ub
        ));
    }
    Ok(out)
}

fn build_vina_top1_complex_pdb(
    complex: &ParsedComplex,
    inputs: &PreppedDockingInputs,
    top_pose: &DockingPoseRow,
    mol_name: &str,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity((inputs.receptor_atoms.len() + complex.ligand_atoms.len()) * 84 + 32);
    let mut serial = 1usize;
    for atom in &inputs.receptor_atoms {
        let rec = if atom.is_metal || atom.res_name == "HOH" {
            "HETATM"
        } else {
            "ATOM  "
        };
        let x = atom.x + complex.centroid[0];
        let y = atom.y + complex.centroid[1];
        let z = atom.z + complex.centroid[2];
        let chain = atom.residue_key.0.chars().next().unwrap_or('A');
        let ins = atom.residue_key.2;
        let name_field = if atom.atom_name.len() >= 4 {
            format!("{:<4.4}", atom.atom_name)
        } else {
            format!(" {:<3}", atom.atom_name)
        };
        let _ = writeln!(
            out,
            "{rec}{:>5} {name_field} {:>3} {chain}{:>4}{ins}   {x:8.3}{y:8.3}{z:8.3}  1.00  0.00          {:>2}",
            ((serial - 1) % 99_999) + 1,
            atom.res_name,
            atom.residue_key.1,
            atom.elem
        );
        serial += 1;
    }
    let lig_res = mol_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(3)
        .collect::<String>()
        .to_ascii_uppercase();
    let res_label = if lig_res.is_empty() { "LIG" } else { &lig_res };
    for (idx, atom) in complex.ligand_atoms.iter().enumerate() {
        let x = f64::from(top_pose.coords_centered[idx * 3]) + complex.centroid[0];
        let y = f64::from(top_pose.coords_centered[idx * 3 + 1]) + complex.centroid[1];
        let z = f64::from(top_pose.coords_centered[idx * 3 + 2]) + complex.centroid[2];
        let name_field = if atom.id.atom_name.len() >= 4 {
            format!("{:<4.4}", atom.id.atom_name)
        } else {
            format!(" {:<3}", atom.id.atom_name)
        };
        let _ = writeln!(
            out,
            "HETATM{:>5} {name_field} {:>3} L   1    {x:8.3}{y:8.3}{z:8.3}  1.00  0.00          {:>2}",
            ((serial - 1) % 99_999) + 1,
            res_label,
            atom.elem
        );
        serial += 1;
    }
    out.push_str("END\n");
    out
}

/// Runs single-ligand AutoDock Vina docking (`vina` or `vinardo` scoring) with live progress.
pub(crate) fn run_vina_docking_with_progress<F>(
    core: &StudioCore,
    spec: &DockingJobSpec,
    mut on_progress: F,
) -> Result<DockingJobResult, CoreError>
where
    F: FnMut(DockingProgressEvent),
{
    let start = Instant::now();
    on_progress(DockingProgressEvent {
        percent: 2,
        stage: "Preparing receptor & ligand PDBQT".to_string(),
        elapsed_ms: 0,
        detail: None,
    });

    let bin = resolve_vina_binary(spec.execution.vina_bin_path.as_deref(), core.bundled_bin_dir())?;
    let target = super::external::resolve_single_dock_target(
        core,
        &spec.complex_id,
        spec.ligand_id.as_deref(),
        &spec.prep,
        &spec.grid_box,
    )?;

    let temp_guard = TempDirGuard::create("kite_studio_vina")?;
    let rec_pdbqt = temp_guard.path.join("receptor.pdbqt");
    let lig_pdbqt = temp_guard.path.join("ligand.pdbqt");
    let cfg_path = temp_guard.path.join("config.txt");
    let out_pdbqt = temp_guard.path.join("poses.pdbqt");

    if let Some(ref payload) = spec.prepared_inputs.vina_receptor_pdbqt {
        fs::write(&rec_pdbqt, &payload.content).map_err(|source| CoreError::Io {
            path: rec_pdbqt.display().to_string(),
            source,
        })?;
    } else {
        write_vina_receptor_pdbqt(&rec_pdbqt, &target.inputs, target.complex.centroid)?;
    }

    let heavy_order_opt: Option<Vec<usize>> =
        if let Some(ref payload) = spec.prepared_inputs.vina_ligand_pdbqt {
            fs::write(&lig_pdbqt, &payload.content).map_err(|source| CoreError::Io {
                path: lig_pdbqt.display().to_string(),
                source,
            })?;
            None
        } else {
            let lig_gen = build_vina_ligand_pdbqt(VinaLigandPdbqtInput {
                mol_name: &target.mol_name,
                atoms: &target.complex.ligand_atoms,
                prepped_atoms: &target.inputs.ligand_atoms,
                bonds: &target.inputs.ligand_bonds,
                explicit_orders: target.explicit_orders.as_deref(),
                explicit_h: &target.explicit_h,
                allow_torsions: spec.prep.ligand.allow_torsion_sampling,
                centroid: target.complex.centroid,
            });
            if !lig_gen.unsupported_elements.is_empty() {
                return Err(CoreError::InvalidDockingConfig {
                    field: "ligand".to_string(),
                    reason: format!(
                        "Unsupported AD4 ligand element(s) ({}) — silent fallback typing is disabled",
                        lig_gen.unsupported_elements.join(", ")
                    ),
                });
            }
            fs::write(&lig_pdbqt, &lig_gen.pdbqt_text).map_err(|source| CoreError::Io {
                path: lig_pdbqt.display().to_string(),
                source,
            })?;
            Some(lig_gen.heavy_index_order)
        };

    let scoring_sf = if spec.scoring.scoring_function == ScoringFunction::Vinardo {
        ScoringFunction::Vinardo
    } else {
        ScoringFunction::VinaEmpirical
    };
    let scoring_arg = vina_scoring_arg(scoring_sf);

    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let cpu = if spec.runtime.threads > 0 {
        spec.runtime.threads.clamp(1, 64)
    } else {
        ((logical_cpus * (spec.runtime.resources_pct as usize).clamp(10, 100)) / 100)
            .clamp(1, 64) as u32
    };
    let num_modes = if spec.export_all_poses {
        50
    } else {
        spec.num_modes.clamp(1, 500)
    };

    let config_txt = write_vina_config_txt(
        &cfg_path,
        &spec.grid_box,
        scoring_arg,
        spec.exhaustiveness,
        num_modes,
        cpu,
        spec.seed,
    )?;

    on_progress(DockingProgressEvent {
        percent: 8,
        stage: format!("Launching AutoDock Vina ({scoring_arg})"),
        elapsed_ms: start.elapsed().as_millis() as u64,
        detail: None,
    });

    let args = vec![
        "--receptor".to_string(),
        rec_pdbqt.display().to_string(),
        "--ligand".to_string(),
        lig_pdbqt.display().to_string(),
        "--config".to_string(),
        cfg_path.display().to_string(),
        "--verbosity".to_string(),
        "1".to_string(),
        "--out".to_string(),
        out_pdbqt.display().to_string(),
    ];
    run_vina_subprocess_with_progress(&bin.path, &args, spec.execution.timeout_secs, start, &mut on_progress)?;

    on_progress(DockingProgressEvent {
        percent: 95,
        stage: "Parsing Vina poses & interactions".to_string(),
        elapsed_ms: start.elapsed().as_millis() as u64,
        detail: None,
    });

    let pdbqt_out_text = fs::read_to_string(&out_pdbqt).map_err(|e| CoreError::ExternalBinaryFailed {
        message: format!("AutoDock Vina did not write output PDBQT: {e}"),
        detail: None,
    })?;
    let parsed_poses = parse_vina_output_pdbqt(
        &pdbqt_out_text,
        target.complex.ligand_atoms.len(),
        heavy_order_opt.as_deref(),
        target.complex.centroid,
    )?;

    let is_redocking = spec
        .ligand_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
        && spec.prepared_inputs.vina_ligand_pdbqt.is_none()
        && !target.complex.ligand_atoms.is_empty();
    let crystal_coords = is_redocking
        .then(|| crate::extract_centered_ligand_coords(&target.complex.ligand_atoms));

    let n_heavy = target.complex.ligand_atoms.len().max(1) as f32;
    let mut poses = Vec::with_capacity(parsed_poses.len());
    for (idx, vp) in parsed_poses.into_iter().enumerate() {
        if !spec.export_all_poses && idx >= spec.num_modes as usize {
            break;
        }
        let hbond_count = analyze_interactions_on_parsed(
            &target.complex,
            &target.metals,
            Some(&vp.coords_centered),
        )
        .iter()
        .filter(|r| r.kind == InteractionKind::HydrogenBond)
        .count();
        let ligand_efficiency = (((-vp.affinity_kcal) / n_heavy) * 1000.0).round() / 1000.0;
        let (crystal_rmsd_angstrom, crystal_rmsd_raw_angstrom) =
            if let Some(ref c_coords) = crystal_coords {
                let (sym, raw) = crate::compute_crystal_redocking_rmsd(
                    c_coords,
                    &vp.coords_centered,
                    &target.complex.ligand_atoms,
                    &target.inputs.ligand_bonds,
                );
                (Some(sym), Some(raw))
            } else {
                (None, None)
            };
        poses.push(DockingPoseRow {
            pose_id: (idx as u32) + 1,
            affinity_kcal: vp.affinity_kcal,
            rmsd_lb: vp.rmsd_lb,
            rmsd_ub: vp.rmsd_ub,
            ligand_efficiency,
            hbond_count,
            coords_centered: vp.coords_centered,
            source_engine: scoring_arg.to_string(),
            engine_rank: (idx as u32) + 1,
            consensus_score: vp.affinity_kcal,
            cnn_rank: None,
            cnn_score: None,
            cnn_affinity_pk: None,
            native_score: Some(vp.affinity_kcal),
            pool_index: None,
            model_scores: None,
            model_affinities_pk: None,
            breakdown: Some(ScoreBreakdown::default()),
            crystal_rmsd_angstrom,
            crystal_rmsd_raw_angstrom,
            is_redock_success: crystal_rmsd_angstrom.map(|r| r < 2.0),
            ..Default::default()
        });
    }
    let best_crystal_rmsd_angstrom = poses
        .iter()
        .filter_map(|p| p.crystal_rmsd_angstrom)
        .reduce(f32::min);
    let crystal_ligand_res = is_redocking.then(|| target.complex.summary.ligand_res.clone());

    let sdf_text = build_vina_multi_pose_sdf(
        &temp_guard.path,
        &target.mol_name,
        &target.complex,
        &target.inputs.ligand_bonds,
        target.explicit_orders.as_deref(),
        scoring_arg,
        &poses,
    )?;

    let mut results_csv = if is_redocking {
        String::from("pose_id,source_engine,affinity_kcal,rmsd_lb,rmsd_ub,crystal_rmsd,ligand_efficiency,hbond_count\n")
    } else {
        String::from("pose_id,source_engine,affinity_kcal,rmsd_lb,rmsd_ub,ligand_efficiency,hbond_count\n")
    };
    let mut results_txt = format!(
        "# AutoDock Vina Docking Results\n# Engine: {} ({scoring_arg})\n# Exhaustiveness: {} | CPU: {cpu} | Seed: {}\n\n",
        bin.version, spec.exhaustiveness, spec.seed
    );
    for p in &poses {
        if let Some(cry_rmsd) = p.crystal_rmsd_angstrom {
            results_csv.push_str(&format!(
                "{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{}\n",
                p.pose_id, scoring_arg, p.affinity_kcal, p.rmsd_lb, p.rmsd_ub, cry_rmsd, p.ligand_efficiency, p.hbond_count
            ));
            results_txt.push_str(&format!(
                "Mode {:>2}: {:>7.3} kcal/mol  rmsd_lb={:.3}  rmsd_ub={:.3}  crystal_rmsd={:.3}  LE={:.3}  HB={}\n",
                p.pose_id, p.affinity_kcal, p.rmsd_lb, p.rmsd_ub, cry_rmsd, p.ligand_efficiency, p.hbond_count
            ));
        } else {
            results_csv.push_str(&format!(
                "{},{},{:.3},{:.3},{:.3},{:.3},{}\n",
                p.pose_id, scoring_arg, p.affinity_kcal, p.rmsd_lb, p.rmsd_ub, p.ligand_efficiency, p.hbond_count
            ));
            results_txt.push_str(&format!(
                "Mode {:>2}: {:>7.3} kcal/mol  rmsd_lb={:.3}  rmsd_ub={:.3}  LE={:.3}  HB={}\n",
                p.pose_id, p.affinity_kcal, p.rmsd_lb, p.rmsd_ub, p.ligand_efficiency, p.hbond_count
            ));
        }
    }

    let cites = vina_citations(scoring_arg);
    let citations_txt = cites
        .iter()
        .map(|c| format!("[{}] {}", c.component, c.text))
        .collect::<Vec<_>>()
        .join("\n\n");
    let complex_top1_pdb = poses.first().map(|top| {
        build_vina_top1_complex_pdb(&target.complex, &target.inputs, top, &target.mol_name)
    });

    let elapsed_ms = start.elapsed().as_millis() as u64;
    let pool_size = poses.len();
    let run_id = (fnv1a32(target.complex.summary.id.as_bytes()) & 0x7fff_ffff).max(1);
    let run_json = serde_json::to_string_pretty(&serde_json::json!({
        "engine": scoring_arg,
        "binary_version": bin.version,
        "exhaustiveness": spec.exhaustiveness,
        "cpu_workers": cpu,
        "seed": spec.seed,
        "pose_count": pool_size,
        "elapsed_seconds": (elapsed_ms as f64) / 1000.0,
    }))
    .ok();

    let mut pool_counts = BTreeMap::new();
    pool_counts.insert(scoring_arg.to_string(), pool_size);

    on_progress(DockingProgressEvent {
        percent: 100,
        stage: "Complete".to_string(),
        elapsed_ms,
        detail: None,
    });

    Ok(DockingJobResult {
        run_id,
        complex_id: target.complex.summary.id,
        ligand_id: spec.ligand_id.clone(),
        engine_mode: format!("vina:{scoring_arg}"),
        pipeline: ApexPipeline::AutoDockVina,
        grid_box: spec.grid_box.clone(),
        ligand_centroid: [
            target.complex.centroid[0] as f32,
            target.complex.centroid[1] as f32,
            target.complex.centroid[2] as f32,
        ],
        poses,
        profile: spec.profile,
        scoring_function: scoring_sf,
        compute_backend: format!("cpu ({cpu} Vina threads)"),
        binary_path: clean_display_path(&bin.path),
        binary_version: bin.version,
        cnn_device: "cpu".to_string(),
        cuda_fallback_reason: None,
        cpu_workers: Some(cpu as usize),
        ligand_torsions: Some(target.inputs.prep_report.ligand_rotatable_bonds),
        seed: spec.seed,
        elapsed_ms,
        search_seconds: Some((elapsed_ms as f64) / 1000.0),
        cnn_seconds: None,
        candidate_pool_size: pool_size,
        scored_pose_count: pool_size,
        exported_pose_count: pool_size,
        pool_counts_by_engine: pool_counts,
        top1_cnn_score: None,
        top1_cnn_affinity_pk: None,
        active_engines: vec![scoring_arg.to_string()],
        citations: cites,
        artifacts: Some(ApexRunArtifacts {
            results_txt: Some(results_txt),
            results_csv: Some(results_csv),
            poses_sdf: Some(sdf_text),
            poses_pdbqt: Some(pdbqt_out_text),
            complex_top1_pdb,
            run_json,
            pocket_text: Some(config_txt),
            citations_txt: Some(citations_txt),
            ..Default::default()
        }),
        prep_summary: Some(target.inputs.prep_report),
        is_redocking,
        crystal_ligand_res,
        best_crystal_rmsd_angstrom,
        ..Default::default()
    })
}

pub(crate) struct VinaBatchRunInput<'a> {
    pub(crate) core: &'a StudioCore,
    pub(crate) bundle: &'a LoadedReceptorBundle,
    pub(crate) snapshot: &'a PreppedReceptorSnapshot,
    pub(crate) metals: &'a [ParsedAtom],
    pub(crate) stored_ligands: &'a [StoredLigand],
    pub(crate) spec: &'a BatchDockingSpec,
    pub(crate) batch_id: &'a str,
    pub(crate) cancel_flag: Arc<AtomicBool>,
    pub(crate) batch_start: Instant,
}

struct VinaPreparedItem<'a> {
    orig_idx: usize,
    stored: &'a StoredLigand,
    lig_complex: ParsedComplex,
    heavy_index_order: Vec<usize>,
    lig_pdbqt_path: PathBuf,
    out_pdbqt_path: PathBuf,
}

/// Runs PyRx-style multi-ligand virtual screening directly through AutoDock Vina workers.
pub(crate) fn run_vina_batch_docking<F>(
    input: VinaBatchRunInput<'_>,
    mut on_progress: F,
) -> Result<BatchDockingReport, CoreError>
where
    F: FnMut(BatchProgressEvent) + Send,
{
    let VinaBatchRunInput {
        core,
        bundle,
        snapshot,
        metals,
        stored_ligands,
        spec,
        batch_id,
        cancel_flag,
        batch_start,
    } = input;

    let _ = batch_id;

    let bin = resolve_vina_binary(spec.execution.vina_bin_path.as_deref(), core.bundled_bin_dir())?;
    let temp_guard = TempDirGuard::create("kite_studio_vina_batch")?;

    let base_inputs = PreppedDockingInputs {
        complex_id: snapshot.base_report.complex_id.clone(),
        ligand_atoms: Vec::new(),
        ligand_bonds: Vec::new(),
        ligand_torsions: Vec::new(),
        receptor_atoms: snapshot.receptor_atoms.clone(),
        flexible_hinges: snapshot.flexible_hinges.clone(),
        prep_report: snapshot.base_report.clone(),
    };
    let rec_pdbqt = temp_guard.path.join("receptor.pdbqt");
    write_vina_receptor_pdbqt(&rec_pdbqt, &base_inputs, bundle.complex.centroid)?;

    let total_ligands = stored_ligands.len();
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let max_workers: usize = spec
        .parallel_jobs
        .filter(|&j| j > 0)
        .map(|j| (j as usize).min(4))
        .unwrap_or_else(|| (logical_cpus / 2).clamp(1, 4))
        .min(total_ligands.max(1));
    let cpus_per_worker = if spec.runtime.threads > 0 {
        spec.runtime.threads.clamp(1, 64)
    } else {
        (logical_cpus / max_workers).clamp(1, 32) as u32
    };

    let scoring_sf = if spec.scoring.scoring_function == ScoringFunction::Vinardo {
        ScoringFunction::Vinardo
    } else {
        ScoringFunction::VinaEmpirical
    };
    let scoring_arg = vina_scoring_arg(scoring_sf);
    let num_modes = if spec.export_all_poses {
        50
    } else {
        spec.num_modes.clamp(1, 500)
    };
    let cfg_path = temp_guard.path.join("config.txt");
    write_vina_config_txt(
        &cfg_path,
        &spec.grid_box,
        scoring_arg,
        spec.exhaustiveness,
        num_modes,
        cpus_per_worker,
        spec.seed,
    )?;

    let target_box_center = [
        f64::from(spec.grid_box.center[0]) - bundle.complex.centroid[0],
        f64::from(spec.grid_box.center[1]) - bundle.complex.centroid[1],
        f64::from(spec.grid_box.center[2]) - bundle.complex.centroid[2],
    ];

    let mut harvested: BTreeMap<usize, BatchLigandResult> = BTreeMap::new();
    let mut work_items: Vec<VinaPreparedItem<'_>> = Vec::with_capacity(total_ligands);
    let mut completed_ligands = 0usize;
    let mut failed_ligands = 0usize;

    for (orig_idx, stored) in stored_ligands.iter().enumerate() {
        let t0 = Instant::now();
        match shift_ligand_to_box_center(stored, target_box_center) {
            Err(err_msg) => {
                failed_ligands += 1;
                harvested.insert(
                    orig_idx,
                    failed_item_result(stored, t0.elapsed().as_millis() as u64, err_msg, None),
                );
            }
            Ok((shifted_atoms, shifted_h)) => {
                let lig_inputs = prepare_batch_ligand_inputs_from_snapshot(
                    snapshot,
                    &shifted_atoms,
                    Some(&stored.parsed.bonds),
                    &shifted_h,
                    &spec.prep,
                );
                let mut lig_complex = bundle.complex.clone();
                lig_complex.ligand_atoms = shifted_atoms;
                lig_complex.summary.ligand_atom_count = lig_complex.ligand_atoms.len();
                lig_complex.summary.ligand_res = stored.item.name.clone();

                let explicit_orders = (!stored.parsed.bond_orders.is_empty())
                    .then_some(stored.parsed.bond_orders.as_slice());
                let lig_gen = build_vina_ligand_pdbqt(VinaLigandPdbqtInput {
                    mol_name: &stored.item.name,
                    atoms: &lig_complex.ligand_atoms,
                    prepped_atoms: &lig_inputs.ligand_atoms,
                    bonds: &lig_inputs.ligand_bonds,
                    explicit_orders,
                    explicit_h: &shifted_h,
                    allow_torsions: spec.prep.ligand.allow_torsion_sampling,
                    centroid: bundle.complex.centroid,
                });
                if !lig_gen.unsupported_elements.is_empty() {
                    let msg = format!(
                        "Unsupported AD4 ligand element(s): {}",
                        lig_gen.unsupported_elements.join(", ")
                    );
                    failed_ligands += 1;
                    harvested.insert(
                        orig_idx,
                        failed_item_result(stored, t0.elapsed().as_millis() as u64, msg, None),
                    );
                    continue;
                }
                let lig_pdbqt_path = temp_guard.path.join(format!("lig_{orig_idx}.pdbqt"));
                let out_pdbqt_path = temp_guard.path.join(format!("out_{orig_idx}.pdbqt"));
                fs::write(&lig_pdbqt_path, &lig_gen.pdbqt_text).map_err(|source| {
                    CoreError::Io {
                        path: lig_pdbqt_path.display().to_string(),
                        source,
                    }
                })?;
                work_items.push(VinaPreparedItem {
                    orig_idx,
                    stored,
                    lig_complex,
                    heavy_index_order: lig_gen.heavy_index_order,
                    lig_pdbqt_path,
                    out_pdbqt_path,
                });
            }
        }
    }

    on_progress(BatchProgressEvent {
        batch_id: batch_id.to_string(),
        status: BatchJobStatus::Running,
        total_ligands,
        completed_ligands,
        failed_ligands,
        current_ligand_id: work_items.first().map(|w| w.stored.item.ligand_id.clone()),
        current_ligand_name: work_items.first().map(|w| w.stored.item.name.clone()),
        latest_result: None,
        elapsed_ms: batch_start.elapsed().as_millis() as u64,
    });

    let queue_idx = AtomicUsize::new(0);
    let (res_tx, res_rx) = std::sync::mpsc::channel::<(usize, BatchLigandResult)>();
    let progress_cb = Mutex::new(&mut on_progress);
    let completed_counter = AtomicUsize::new(completed_ligands);
    let failed_counter = AtomicUsize::new(failed_ligands);

    std::thread::scope(|s| {
        for _ in 0..max_workers {
            let q = &queue_idx;
            let items = &work_items;
            let tx = res_tx.clone();
            let cf = &cancel_flag;
            let bin_path = &bin.path;
            let rec_p = &rec_pdbqt;
            let cfg_p = &cfg_path;
            let pcb = &progress_cb;
            let comp_c = &completed_counter;
            let fail_c = &failed_counter;
            s.spawn(move || {
                loop {
                    let idx = q.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    let item = &items[idx];
                    if cf.load(Ordering::Relaxed)
                        || batch_start.elapsed().as_secs() >= spec.execution.timeout_secs.max(1)
                    {
                        let r = skipped_item_result(item.stored, "Cancelled or batch timeout reached");
                        let _ = tx.send((item.orig_idx, r));
                        continue;
                    }
                    let item_t0 = Instant::now();
                    let args = vec![
                        "--receptor".to_string(),
                        rec_p.display().to_string(),
                        "--ligand".to_string(),
                        item.lig_pdbqt_path.display().to_string(),
                        "--config".to_string(),
                        cfg_p.display().to_string(),
                        "--verbosity".to_string(),
                        "0".to_string(),
                        "--out".to_string(),
                        item.out_pdbqt_path.display().to_string(),
                    ];
                    let rem_timeout = spec
                        .execution
                        .timeout_secs
                        .saturating_sub(batch_start.elapsed().as_secs())
                        .max(5);
                    let run_res = run_vina_subprocess_with_progress(
                        bin_path,
                        &args,
                        rem_timeout,
                        item_t0,
                        |_| {},
                    );
                    let item_ms = item_t0.elapsed().as_millis() as u64;
                    let item_result = match run_res {
                        Err(err) => {
                            fail_c.fetch_add(1, Ordering::Relaxed);
                            failed_item_result(item.stored, item_ms, err.to_string(), None)
                        }
                        Ok(()) => match fs::read_to_string(&item.out_pdbqt_path)
                            .map_err(|e| CoreError::ExternalBinaryFailed {
                                message: format!("failed reading Vina output PDBQT: {e}"),
                                detail: None,
                            })
                            .and_then(|txt| {
                                parse_vina_output_pdbqt(
                                    &txt,
                                    item.lig_complex.ligand_atoms.len(),
                                    Some(&item.heavy_index_order),
                                    bundle.complex.centroid,
                                )
                            }) {
                            Err(err) => {
                                fail_c.fetch_add(1, Ordering::Relaxed);
                                failed_item_result(item.stored, item_ms, err.to_string(), None)
                            }
                            Ok(parsed_poses) => {
                                let n_heavy = item.lig_complex.ligand_atoms.len().max(1) as f32;
                                let mut pose_rows = Vec::with_capacity(parsed_poses.len());
                                for (pi, vp) in parsed_poses.into_iter().enumerate() {
                                    if !spec.export_all_poses && pi >= spec.num_modes as usize {
                                        break;
                                    }
                                    let hb = analyze_interactions_on_parsed(
                                        &item.lig_complex,
                                        metals,
                                        Some(&vp.coords_centered),
                                    )
                                    .iter()
                                    .filter(|r| r.kind == InteractionKind::HydrogenBond)
                                    .count();
                                    let le = (((-vp.affinity_kcal) / n_heavy) * 1000.0).round()
                                        / 1000.0;
                                    pose_rows.push(DockingPoseRow {
                                        pose_id: (pi as u32) + 1,
                                        affinity_kcal: vp.affinity_kcal,
                                        rmsd_lb: vp.rmsd_lb,
                                        rmsd_ub: vp.rmsd_ub,
                                        ligand_efficiency: le,
                                        hbond_count: hb,
                                        coords_centered: vp.coords_centered,
                                        source_engine: scoring_arg.to_string(),
                                        engine_rank: (pi as u32) + 1,
                                        consensus_score: vp.affinity_kcal,
                                        cnn_rank: None,
                                        cnn_score: None,
                                        cnn_affinity_pk: None,
                                        native_score: Some(vp.affinity_kcal),
                                        pool_index: None,
                                        model_scores: None,
                                        model_affinities_pk: None,
                                        breakdown: Some(ScoreBreakdown::default()),
                                        crystal_rmsd_angstrom: None,
                                        crystal_rmsd_raw_angstrom: None,
                                        ..Default::default()
                                    });
                                }
                                if let Some(best) = pose_rows.first() {
                                    comp_c.fetch_add(1, Ordering::Relaxed);
                                    BatchLigandResult {
                                        rank: 0,
                                        ligand_id: item.stored.item.ligand_id.clone(),
                                        ligand_name: item.stored.item.name.clone(),
                                        source_file: item.stored.item.source_file.clone(),
                                        format: item.stored.item.format,
                                        status: BatchItemStatus::Completed,
                                        heavy_atom_count: item.stored.item.heavy_atom_count,
                                        rotatable_bonds: item.stored.item.rotatable_bonds,
                                        molecular_weight: item.stored.item.molecular_weight,
                                        best_affinity_kcal: Some(best.affinity_kcal),
                                        best_cnn_score: None,
                                        best_cnn_affinity_pk: None,
                                        best_native_score: best.native_score,
                                        best_ligand_efficiency: Some(best.ligand_efficiency),
                                        best_hbond_count: best.hbond_count,
                                        best_source_engine: scoring_arg.to_string(),
                                        pose_count: pose_rows.len(),
                                        elapsed_ms: item_ms,
                                        poses: pose_rows,
                                        log_tail: None,
                                        error: None,
                                        ..Default::default()
                                    }
                                } else {
                                    fail_c.fetch_add(1, Ordering::Relaxed);
                                    failed_item_result(
                                        item.stored,
                                        item_ms,
                                        "no valid Vina poses produced".to_string(),
                                        None,
                                    )
                                }
                            }
                        },
                    };

                    if let Ok(mut cb) = pcb.lock() {
                        cb(BatchProgressEvent {
                            batch_id: batch_id.to_string(),
                            status: BatchJobStatus::Running,
                            total_ligands,
                            completed_ligands: comp_c.load(Ordering::Relaxed),
                            failed_ligands: fail_c.load(Ordering::Relaxed),
                            current_ligand_id: Some(item.stored.item.ligand_id.clone()),
                            current_ligand_name: Some(item.stored.item.name.clone()),
                            latest_result: Some(item_result.clone()),
                            elapsed_ms: batch_start.elapsed().as_millis() as u64,
                        });
                    }
                    let _ = tx.send((item.orig_idx, item_result));
                }
            });
        }
        drop(res_tx);
    });

    for (orig_idx, res) in res_rx {
        harvested.insert(orig_idx, res);
    }

    completed_ligands = completed_counter.load(Ordering::Relaxed);
    failed_ligands = failed_counter.load(Ordering::Relaxed);
    let was_cancelled = cancel_flag.load(Ordering::Relaxed);

    let results = finalize_batch_results(harvested);
    let job_status = if was_cancelled {
        BatchJobStatus::Cancelled
    } else if completed_ligands == 0 && failed_ligands > 0 {
        BatchJobStatus::Failed
    } else {
        BatchJobStatus::Completed
    };

    let report = BatchDockingReport {
        batch_id: batch_id.to_string(),
        complex_id: bundle.complex.summary.id.clone(),
        status: job_status,
        engine_mode: format!("vina:{scoring_arg}"),
        pipeline: ApexPipeline::AutoDockVina,
        binary_path: clean_display_path(&bin.path),
        binary_version: bin.version,
        profile: spec.profile,
        scoring_function: scoring_sf,
        grid_box: spec.grid_box.clone(),
        prep: spec.prep.clone(),
        ligand_centroid: [
            bundle.complex.centroid[0] as f32,
            bundle.complex.centroid[1] as f32,
            bundle.complex.centroid[2] as f32,
        ],
        seed: spec.seed,
        total_ligands,
        completed_ligands,
        failed_ligands,
        elapsed_ms: batch_start.elapsed().as_millis() as u64,
        results,
        ..Default::default()
    };

    core.batch_state().store_report(report.clone());
    on_progress(BatchProgressEvent {
        batch_id: batch_id.to_string(),
        status: job_status,
        total_ligands,
        completed_ligands,
        failed_ligands,
        current_ligand_id: None,
        current_ligand_name: None,
        latest_result: None,
        elapsed_ms: report.elapsed_ms,
    });

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::apex::prep::prepare_docking_inputs_from_parts;
    use crate::formats::parse_ligands_text;
    use kite_proto::{LigandFormat, PrepConfig};

    fn workspace_fixtures() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures")
    }

    fn validate_pdbqt_branch_nesting(pdbqt: &str) -> (usize, usize) {
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let mut serials_defined: BTreeSet<usize> = BTreeSet::new();
        let mut expected_child_serial: Option<usize> = None;
        let mut branches = 0usize;
        let mut atom_lines = 0usize;
        let mut in_root = false;
        let mut saw_torsdof = false;

        for line in pdbqt.lines() {
            let trimmed = line.trim();
            if trimmed == "ROOT" {
                assert!(!in_root, "duplicate ROOT");
                in_root = true;
            } else if trimmed == "ENDROOT" {
                assert!(in_root, "ENDROOT without ROOT");
                in_root = false;
            } else if let Some(rest) = trimmed.strip_prefix("BRANCH ") {
                let nums: Vec<usize> = rest
                    .split_whitespace()
                    .filter_map(|s| s.parse::<usize>().ok())
                    .collect();
                assert_eq!(nums.len(), 2, "invalid BRANCH line: {trimmed}");
                let (p, c) = (nums[0], nums[1]);
                assert!(
                    serials_defined.contains(&p),
                    "BRANCH parent serial {p} not defined before {trimmed}"
                );
                assert!(p < c, "expected parent {p} < child {c}");
                assert!(
                    expected_child_serial.is_none(),
                    "previous BRANCH missing child atom before nested BRANCH"
                );
                expected_child_serial = Some(c);
                stack.push((p, c));
                branches += 1;
            } else if let Some(rest) = trimmed.strip_prefix("ENDBRANCH ") {
                let nums: Vec<usize> = rest
                    .split_whitespace()
                    .filter_map(|s| s.parse::<usize>().ok())
                    .collect();
                assert_eq!(nums.len(), 2);
                let top = stack.pop().expect("unmatched ENDBRANCH");
                assert_eq!(top, (nums[0], nums[1]), "ENDBRANCH nesting mismatch");
            } else if trimmed.starts_with("TORSDOF ") {
                assert!(stack.is_empty(), "unclosed BRANCH before TORSDOF");
                saw_torsdof = true;
            } else if trimmed.starts_with("ATOM") || trimmed.starts_with("HETATM") {
                let serial: usize = line[6..11].trim().parse().expect("valid atom serial");
                if let Some(exp_c) = expected_child_serial.take() {
                    assert_eq!(
                        serial, exp_c,
                        "first atom inside BRANCH must match child serial {exp_c}"
                    );
                }
                assert!(serials_defined.insert(serial), "duplicate serial {serial}");
                atom_lines += 1;
            }
        }
        assert!(saw_torsdof, "missing TORSDOF");
        assert!(stack.is_empty(), "unclosed BRANCH at EOF");
        (branches, atom_lines)
    }

    #[test]
    fn receptor_pdbqt_on_2hyy_has_valid_ad4_types_and_polar_hydrogens() {
        let core = StudioCore::new(workspace_fixtures());
        let bundle = core.load_receptor_bundle("2HYY").expect("2HYY loads");
        let gbox = core.auto_grid_box("2HYY", 4.0).expect("auto box");
        let prepped = prepare_docking_inputs_from_parts(
            &bundle.complex,
            &bundle.aux,
            None,
            None,
            None,
            &gbox,
            &PrepConfig::default(),
        )
        .expect("prep inputs");

        let guard = TempDirGuard::create("kite_vina_rec_test").expect("tmp dir");
        let rec_path = guard.path.join("receptor.pdbqt");
        write_vina_receptor_pdbqt(&rec_path, &prepped, bundle.complex.centroid)
            .expect("write receptor pdbqt");
        let txt = fs::read_to_string(&rec_path).expect("read receptor pdbqt");

        let mut hd_count = 0usize;
        let mut arom_c_count = 0usize;
        let mut valid_atoms = 0usize;
        for line in txt.lines() {
            if line.starts_with("ATOM") || line.starts_with("HETATM") {
                valid_atoms += 1;
                let ad = line[76..].trim();
                assert!(
                    matches!(ad, "A" | "C" | "N" | "NA" | "OA" | "SA" | "S" | "HD"),
                    "unexpected receptor AD4 type {ad:?} in line: {line}"
                );
                if ad == "HD" {
                    hd_count += 1;
                }
                if ad == "A" {
                    arom_c_count += 1;
                }
            }
        }
        assert!(valid_atoms > bundle.complex.protein_atoms.len());
        assert!(hd_count > 100, "expected backbone + sidechain polar HD atoms");
        assert!(arom_c_count > 50, "expected aromatic carbons typed as A");
    }

    #[test]
    fn ligand_pdbqt_on_2hyy_4dfr_3htb_and_mini_library_validates_tree_and_bijection() {
        let core = StudioCore::new(workspace_fixtures());
        for cid in ["2HYY", "4DFR", "3HTB"] {
            let bundle = core.load_receptor_bundle(cid).expect("complex loads");
            let gbox = core.auto_grid_box(cid, 4.0).expect("auto box");
            let prepped = prepare_docking_inputs_from_parts(
                &bundle.complex,
                &bundle.aux,
                None,
                None,
                None,
                &gbox,
                &PrepConfig::default(),
            )
            .expect("prep");

            let gen = build_vina_ligand_pdbqt(VinaLigandPdbqtInput {
                mol_name: &bundle.complex.summary.ligand_res,
                atoms: &bundle.complex.ligand_atoms,
                prepped_atoms: &prepped.ligand_atoms,
                bonds: &prepped.ligand_bonds,
                explicit_orders: None,
                explicit_h: &bundle.aux.explicit_ligand_h,
                allow_torsions: true,
                centroid: bundle.complex.centroid,
            });
            let (branches, atom_lines) = validate_pdbqt_branch_nesting(&gen.pdbqt_text);
            assert_eq!(branches, gen.active_torsions);
            assert!(atom_lines >= bundle.complex.ligand_atoms.len());
            if cid == "2HYY" {
                assert!(gen.active_torsions >= 6, "imatinib has rotatable bonds");
                assert!(
                    gen.pdbqt_text
                        .lines()
                        .any(|l| (l.starts_with("HETATM") || l.starts_with("ATOM"))
                            && l.get(76..).map(str::trim) == Some("A")),
                    "expected aromatic A carbons"
                );
            }
            if cid == "4DFR" {
                assert!(gen.active_torsions >= 7, "methotrexate has rotatable bonds");
            }
            // Verify bijection on heavy atom indices 0..n_heavy
            let mut sorted = gen.heavy_index_order.clone();
            sorted.sort_unstable();
            let expected: Vec<usize> = (0..bundle.complex.ligand_atoms.len()).collect();
            assert_eq!(sorted, expected);

            // Rigid mode check -> TORSDOF 0
            let rigid = build_vina_ligand_pdbqt(VinaLigandPdbqtInput {
                mol_name: &bundle.complex.summary.ligand_res,
                atoms: &bundle.complex.ligand_atoms,
                prepped_atoms: &prepped.ligand_atoms,
                bonds: &prepped.ligand_bonds,
                explicit_orders: None,
                explicit_h: &bundle.aux.explicit_ligand_h,
                allow_torsions: false,
                centroid: bundle.complex.centroid,
            });
            assert_eq!(rigid.active_torsions, 0);
            assert!(rigid.pdbqt_text.contains("TORSDOF 0"));
        }

        // Also check mini_library.sdf Cl/Br/F TitleCase formatting
        let sdf_txt = fs::read_to_string(workspace_fixtures().join("samples").join("mini_library.sdf"))
            .expect("mini_library.sdf");
        let (ligs, skipped) = parse_ligands_text("mini_library.sdf", &sdf_txt, LigandFormat::Sdf)
            .expect("parse mini_library");
        assert!(!ligs.is_empty(), "expected parsed ligands from mini_library.sdf");
        assert_eq!(skipped.len(), 1, "expected only Corrupted_Entry skipped: {skipped:?}");
        for lig in &ligs {
            let gen = build_vina_ligand_pdbqt(VinaLigandPdbqtInput {
                mol_name: &lig.name,
                atoms: &lig.atoms,
                prepped_atoms: &[],
                bonds: &lig.bonds,
                explicit_orders: Some(&lig.bond_orders),
                explicit_h: &lig.explicit_h,
                allow_torsions: true,
                centroid: [0.0, 0.0, 0.0],
            });
            let (branches, _) = validate_pdbqt_branch_nesting(&gen.pdbqt_text);
            assert_eq!(branches, gen.active_torsions);
            assert!(!gen.pdbqt_text.contains(" CL"), "must use Cl, not CL");
            assert!(!gen.pdbqt_text.contains(" BR"), "must use Br, not BR");
        }
    }

    #[test]
    fn parse_vina_output_pdbqt_unpermutes_reordered_heavy_atoms() {
        // Suppose original heavy indices were [0, 1, 2], emitted in PDBQT as [2, 0, 1] plus an HD.
        let fake_out = "\
MODEL 1
REMARK VINA RESULT:    -8.912      0.000      0.000
ROOT
HETATM    1  C3  LIG     1      12.000  20.000  30.000  1.00  0.00    +0.000 C
HETATM    2  HD  LIG     1      12.900  20.000  30.000  1.00  0.00    +0.200 HD
ENDROOT
BRANCH 1 3
HETATM    3  C1  LIG     1      10.000  20.000  30.000  1.00  0.00    +0.000 C
HETATM    4  O2  LIG     1      11.000  21.000  30.000  1.00  0.00    -0.300 OA
ENDBRANCH 1 3
TORSDOF 1
ENDMDL
";
        let order = [2usize, 0usize, 1usize];
        let poses = parse_vina_output_pdbqt(fake_out, 3, Some(&order), [10.0, 20.0, 30.0])
            .expect("parse poses");
        assert_eq!(poses.len(), 1);
        assert!((poses[0].affinity_kcal - (-8.912)).abs() < 1e-3);
        // Atom 0 (x=10-10=0), Atom 1 (x=11-10=1, y=21-20=1), Atom 2 (x=12-10=2)
        assert!((poses[0].coords_centered[0] - 0.0).abs() < 1e-4);
        assert!((poses[0].coords_centered[3] - 1.0).abs() < 1e-4);
        assert!((poses[0].coords_centered[4] - 1.0).abs() < 1e-4);
        assert!((poses[0].coords_centered[6] - 2.0).abs() < 1e-4);
    }
}
