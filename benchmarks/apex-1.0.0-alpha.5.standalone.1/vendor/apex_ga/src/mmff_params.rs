//! Pure-Rust MMFF94 torsion parameter lookup (`MMFFTOR` / `MMFFDEF` / `MMFFPROP` / `MMFFAROM`,
//! bond and 4/5-ring torsion typing, 5-stage wildcard/secondary-type precedence, empirical fallback,
//! and zero-term omission) ported from RDKit `Release_2025_09_4`:
//! - `Code/ForceField/MMFF/Params.h` (`MMFFTorCollection::getMMFFTorParams`, `isDoubleZero`)
//! - `Code/ForceField/MMFF/Params.cpp` (`defaultMMFFArom`, `defaultMMFFDef`, `defaultMMFFProp`, `defaultMMFFTor`)
//! - `Code/GraphMol/ForceFieldHelpers/MMFF/AtomTyper.cpp` (`getMMFFBondType`, `isTorsionInRingOfSize4or5`,
//!   `getMMFFTorsionType`, `getMMFFTorsionEmpiricalRuleParams`, `getMMFFTorsionParams`)
//! - `Code/GraphMol/Aromaticity.cpp` (`setMMFFAromaticity`)
//!
//! RDKit is BSD 3-Clause licensed; see `LICENSE-RDKIT.txt`.

#[path = "mmff_params_tables.rs"]
mod tables;

use crate::prepare::mol::{Hyb, Mol, Perception};
use tables::{MmffProp, Tables};
pub(crate) use tables::load as load_tables;

#[inline]
fn is_double_zero(x: f64) -> bool {
    x > -1.0e-10 && x < 1.0e-10
}

#[inline]
fn is_mmff_aromatic_type(tables: &Tables, atom_type: u8) -> bool {
    tables.aromatic.binary_search(&atom_type).is_ok()
}

#[inline]
fn periodic_table_row(atomic_num: u8) -> u8 {
    match atomic_num {
        3..=10 => 1,
        11..=18 => 2,
        19..=36 => 3,
        37..=54 => 4,
        _ => 0,
    }
}

#[inline]
fn mmff_prop(tables: &Tables, atom_type: u8) -> Option<MmffProp> {
    tables.properties.get(atom_type as usize).copied().flatten()
}

#[inline]
fn mmff_def(tables: &Tables, atom_type: u8) -> Option<[u8; 4]> {
    tables.definitions.get(atom_type as usize).copied().flatten()
}

/// Computes MMFF94 aromatic bond flags on Kekulized `mol.bonds` without mutating `mol`
/// (`Code/GraphMol/Aromaticity.cpp`: `setMMFFAromaticity`).
fn mmff_aromatic_bonds(mol: &Mol, perception: &Perception) -> Vec<bool> {
    let mut arom_bond = vec![false; mol.bonds.len()];
    let rings = &perception.rings;
    if rings.is_empty() {
        return arom_bond;
    }

    let n = mol.len();
    let mut arom_atom = vec![false; n];
    let mut arom_bit = vec![false; n];
    let mut arom_ring = vec![false; rings.len()];
    let mut arom_rings_all_set = false;
    let mut n_arom_set: isize = 0;
    let mut old_n_arom_set: isize = -1;

    while !arom_rings_all_set && n_arom_set > old_n_arom_set {
        for (ri, ring) in rings.iter().enumerate() {
            let rsz = ring.len();
            let mut pi_e: u32 = 0;
            let mut move_to_next_ring = false;
            let mut is_nos_in_ring = false;
            let mut exo_double_bond = false;

            for j in 0..rsz {
                if move_to_next_ring {
                    break;
                }
                let a = ring[j];
                let za = mol.z(a);
                let total_deg = mol.adj[a].len() + perception.implicit_h[a];
                if za == 7 || za == 8 || (za == 16 && total_deg == 2) {
                    is_nos_in_ring = true;
                }
                let next_in_ring = if j + 1 == rsz { ring[0] } else { ring[j + 1] };
                let Some(bi_ring) = mol.bond_between(a, next_in_ring) else {
                    move_to_next_ring = true;
                    break;
                };
                if mol.bonds[bi_ring].order == 2 {
                    pi_e += 2;
                } else {
                    let total_val = mol.explicit_valence(a) as usize + perception.implicit_h[a];
                    if za != 6 && !(za == 7 && total_val == 4) {
                        continue;
                    }
                    for &(nbr, bi_nbr) in &mol.adj[a] {
                        if ring.contains(&nbr) {
                            continue;
                        }
                        let bo = mol.bonds[bi_nbr].order;
                        if bo == 1 {
                            continue;
                        }
                        if perception.atom_in_ring[nbr] && !arom_bit[nbr] {
                            move_to_next_ring = true;
                            break;
                        }
                        if bo == 2 {
                            if arom_atom[nbr] {
                                pi_e += 1;
                            } else {
                                exo_double_bond = true;
                            }
                        }
                    }
                }
            }

            if move_to_next_ring {
                continue;
            }

            let mut can_be_aromatic = true;
            for &a in ring {
                arom_bit[a] = true;
                let za = mol.z(a);
                if (za == 6 || za == 7) && perception.hyb[a] != Hyb::Sp2 {
                    can_be_aromatic = false;
                }
            }
            if !can_be_aromatic {
                continue;
            }
            if is_nos_in_ring && !exo_double_bond && (rsz % 2 == 1) {
                pi_e += 2;
            }
            if pi_e > 2 && ((pi_e - 2) % 4 == 0) {
                arom_ring[ri] = true;
                for &a in ring {
                    arom_atom[a] = true;
                }
            }
        }

        old_n_arom_set = n_arom_set;
        n_arom_set = 0;
        arom_rings_all_set = true;
        for ring in rings {
            for &a in ring {
                if arom_bit[a] {
                    n_arom_set += 1;
                } else {
                    arom_rings_all_set = false;
                }
            }
        }
    }

    for (ri, ring) in rings.iter().enumerate() {
        if !arom_ring[ri] {
            continue;
        }
        let rsz = ring.len();
        for j in 0..rsz {
            let next_in_ring = if j + 1 == rsz { ring[0] } else { ring[j + 1] };
            if let Some(bi) = mol.bond_between(ring[j], next_in_ring) {
                arom_bond[bi] = true;
            }
        }
    }

    arom_bond
}

/// `MMFFMolProperties::getMMFFBondType` (`AtomTyper.cpp:2457-2475`).
#[inline]
fn mmff_bond_type(tables: &Tables, mol: &Mol, arom_bond: &[bool], types: &[u8], bi: usize, u: usize, v: usize) -> Option<u8> {
    let p1 = mmff_prop(tables, types[u])?;
    let p2 = mmff_prop(tables, types[v])?;
    let is_single = !arom_bond[bi] && mol.bonds[bi].order == 1;
    let bt = if is_single && ((p1.sbmb != 0 && p2.sbmb != 0) || (p1.arom != 0 && p2.arom != 0)) {
        1
    } else {
        0
    };
    Some(bt)
}

/// `isTorsionInRingOfSize4or5` (`AtomTyper.cpp:403-447`), assuming `(i, j)`, `(j, k)`, `(k, l)` are bonded.
fn torsion_ring_size_4_or_5(mol: &Mol, i: usize, j: usize, k: usize, l: usize) -> u8 {
    if mol.bond_between(l, i).is_some() {
        return 4;
    }
    for &(nb_i, _) in &mol.adj[i] {
        if nb_i == j {
            continue;
        }
        if mol.adj[l].iter().any(|&(nb_l, _)| nb_l != k && nb_l == nb_i) {
            return 5;
        }
    }
    0
}

/// `MMFFTorCollection::getMMFFTorParams` (`Params.h:822-937`).
fn lookup_tor_table(
    tables: &Tables,
    tor_type_pair: (u8, u8),
    ti: u8,
    tj: u8,
    tk: u8,
    tl: u8,
) -> Option<(u8, [f64; 3])> {
    let def_i = mmff_def(tables, ti)?;
    let def_l = mmff_def(tables, tl)?;
    if tj == 0 || tk == 0 {
        return None;
    }

    let mut found: Option<[f64; 3]> = None;
    let mut iter: usize = 0;
    let mut can_tor_type: u8 = tor_type_pair.0;
    let mut max_iter: usize = 5;

    while ((iter < max_iter) && (found.is_none() || max_iter == 4))
        || (iter == 4 && tor_type_pair.0 == 5 && tor_type_pair.1 != 0)
    {
        if max_iter == 5 && iter == 4 {
            max_iter = 4;
            iter = 0;
            can_tor_type = tor_type_pair.1;
        }
        let (i_wc, l_wc) = match iter {
            1 => (1, 3),
            2 => (3, 1),
            _ => (iter, iter),
        };
        let mut can_i = def_i[i_wc];
        let mut can_j = tj;
        let mut can_k = tk;
        let mut can_l = def_l[l_wc];
        if can_j > can_k {
            std::mem::swap(&mut can_j, &mut can_k);
            std::mem::swap(&mut can_i, &mut can_l);
        } else if can_j == can_k && can_i > can_l {
            std::mem::swap(&mut can_i, &mut can_l);
        }

        let key = [can_j, can_k, can_i, can_l, can_tor_type];
        if let Ok(pos) = tables.torsions.binary_search_by_key(&key, |&(k, _)| k) {
            found = Some(tables.torsions[pos].1.map(f64::from_bits));
            if max_iter == 4 {
                break;
            }
        }
        iter += 1;
    }

    found.map(|vals| (can_tor_type, vals))
}

/// `MMFFMolProperties::getMMFFTorsionEmpiricalRuleParams` (`AtomTyper.cpp:2880-3067`).
fn empirical_torsion_params(
    tables: &Tables,
    zj: u8,
    zk: u8,
    tj: u8,
    tk: u8,
    jk_is_arom: bool,
    jk_kekule_order: u8,
) -> Option<[f64; 3]> {
    let pj = mmff_prop(tables, tj)?;
    let pk = mmff_prop(tables, tk)?;

    fn uvw(z: u8) -> (f64, f64, f64) {
        match z {
            6 => (2.0, 2.12, 0.0),
            7 => (2.0, 1.5, 0.0),
            8 => (2.0, 0.2, 2.0),
            14 => (1.25, 1.22, 0.0),
            15 => (1.25, 2.40, 0.0),
            16 => (1.25, 0.49, 8.0),
            _ => (0.0, 0.0, 0.0),
        }
    }

    let (u0, v0, w0) = uvw(zj);
    let (u1, v1_const, w1) = uvw(zk);
    let n_jk = ((pj.crd as i32 - 1) * (pk.crd as i32 - 1)) as f64;
    let is_single = !jk_is_arom && jk_kekule_order == 1;
    let is_double = !jk_is_arom && jk_kekule_order == 2;

    let mut v1 = 0.0;
    let mut v2 = 0.0;
    let mut v3 = 0.0;

    // Rule (a)
    if pj.linh != 0 || pk.linh != 0 {
        v1 = 0.0;
        v2 = 0.0;
        v3 = 0.0;
    }
    // Rule (b)
    else if is_mmff_aromatic_type(tables, tj) && is_mmff_aromatic_type(tables, tk) && jk_is_arom {
        let beta = if (pj.val == 3 && pk.val == 4) || (pj.val == 4 && pk.val == 3) {
            3.0
        } else {
            6.0
        };
        let pi_jk = if pj.pilp == 0 && pk.pilp == 0 { 0.5 } else { 0.3 };
        v2 = beta * pi_jk * (u0 * u1).sqrt();
    }
    // Rule (c)
    else if is_double {
        let beta = 6.0;
        let pi_jk = if pj.mltb == 2 && pk.mltb == 2 { 1.0 } else { 0.4 };
        v2 = beta * pi_jk * (u0 * u1).sqrt();
    }
    // Rule (d)
    else if pj.crd == 4 && pk.crd == 4 {
        v3 = (v0 * v1_const).sqrt() / n_jk;
    }
    // Rule (e)
    else if pj.crd == 4 && pk.crd != 4 {
        if (pk.crd == 3 && (pk.val == 4 || pk.val == 34 || pk.mltb != 0))
            || (pk.crd == 2 && (pk.val == 3 || pk.mltb != 0))
        {
            v1 = 0.0;
            v2 = 0.0;
            v3 = 0.0;
        } else {
            v3 = (v0 * v1_const).sqrt() / n_jk;
        }
    }
    // Rule (f)
    else if pk.crd == 4 && pj.crd != 4 {
        if (pj.crd == 3 && (pj.val == 4 || pj.val == 34 || pj.mltb != 0))
            || (pj.crd == 2 && (pj.val == 3 || pj.mltb != 0))
        {
            v1 = 0.0;
            v2 = 0.0;
            v3 = 0.0;
        } else {
            v3 = (v0 * v1_const).sqrt() / n_jk;
        }
    }
    // Rule (g)
    else if (is_single && pj.mltb != 0 && pk.mltb != 0)
        || (pj.mltb != 0 && pk.pilp != 0)
        || (pj.pilp != 0 && pk.mltb != 0)
    {
        if pj.pilp != 0 && pk.pilp != 0 {
            v1 = 0.0;
            v2 = 0.0;
            v3 = 0.0;
        } else if pj.pilp != 0 && pk.mltb != 0 {
            let beta = 6.0;
            let pi_jk = if pj.mltb == 1 {
                0.5
            } else if periodic_table_row(zj) == 2 && periodic_table_row(zk) == 2 {
                0.3
            } else {
                0.15
            };
            v2 = beta * pi_jk * (u0 * u1).sqrt();
        } else if pk.pilp != 0 && pj.mltb != 0 {
            let beta = 6.0;
            let pi_jk = if pk.mltb == 1 {
                0.5
            } else if periodic_table_row(zj) == 2 && periodic_table_row(zk) == 2 {
                0.3
            } else {
                0.15
            };
            v2 = beta * pi_jk * (u0 * u1).sqrt();
        } else if (pj.mltb == 1 || pk.mltb == 1) && (zj != 6 || zk != 6) {
            v2 = 6.0 * 0.4 * (u0 * u1).sqrt();
        } else {
            v2 = 6.0 * 0.15 * (u0 * u1).sqrt();
        }
    }
    // Rule (h)
    else if (zj == 8 || zj == 16) && (zk == 8 || zk == 16) {
        v2 = -(w0 * w1).sqrt();
    } else {
        v3 = (v0 * v1_const).sqrt() / n_jk;
    }

    Some([v1, v2, v3])
}

/// Returns `(torsion_type, [V1, V2, V3])` matching RDKit `MMFFMolProperties::getMMFFTorsionParams`,
/// or `None` when the quartet is invalid, any atom is untyped (`0`), or all three Fourier barriers vanish.
#[allow(dead_code)]
pub(crate) fn torsion_parameters_with_type(
    tables: &Tables,
    mol: &Mol,
    perception: &Perception,
    types: &[u8],
    quartet: [usize; 4],
) -> Option<(u8, [f64; 3])> {
    let n = mol.len();
    let [i, j, k, l] = quartet;
    if types.len() < n || i >= n || j >= n || k >= n || l >= n {
        return None;
    }
    if types[..n].contains(&0) {
        return None;
    }

    let bi_ij = mol.bond_between(i, j)?;
    let bi_jk = mol.bond_between(j, k)?;
    let bi_kl = mol.bond_between(k, l)?;

    let arom_bond = mmff_aromatic_bonds(mol, perception);
    let bt_ij = mmff_bond_type(tables, mol, &arom_bond, types, bi_ij, i, j)?;
    let bt_jk = mmff_bond_type(tables, mol, &arom_bond, types, bi_jk, j, k)?;
    let bt_kl = mmff_bond_type(tables, mol, &arom_bond, types, bi_kl, k, l)?;

    let mut tor_type = bt_jk;
    let mut second_tor_type = 0u8;
    let jk_is_single = !arom_bond[bi_jk] && mol.bonds[bi_jk].order == 1;
    if bt_jk == 0 && jk_is_single && (bt_ij == 1 || bt_kl == 1) {
        tor_type = 2;
    }

    let ring_size = torsion_ring_size_4_or_5(mol, i, j, k, l);
    if ring_size == 4 && mol.bond_between(i, k).is_none() && mol.bond_between(j, l).is_none() {
        second_tor_type = tor_type;
        tor_type = 4;
    } else if ring_size == 5
        && (types[i] == 1 || types[j] == 1 || types[k] == 1 || types[l] == 1)
    {
        second_tor_type = tor_type;
        tor_type = 5;
    }

    let (ti, tj, tk, tl) = (types[i], types[j], types[k], types[l]);
    let (resolved_tor_type, coeffs) =
        if let Some((matched_tt, vals)) = lookup_tor_table(tables, (tor_type, second_tor_type), ti, tj, tk, tl) {
            let reported_tt = if matched_tt != 0 { matched_tt } else { tor_type };
            (reported_tt, vals)
        } else {
            let vals = empirical_torsion_params(
                tables,
                mol.z(j),
                mol.z(k),
                tj,
                tk,
                arom_bond[bi_jk],
                mol.bonds[bi_jk].order,
            )?;
            (tor_type, vals)
        };

    if is_double_zero(coeffs[0]) && is_double_zero(coeffs[1]) && is_double_zero(coeffs[2]) {
        None
    } else {
        Some((resolved_tor_type, coeffs))
    }
}

/// Returns MMFF94 torsional Fourier constants `[V1, V2, V3]` (`kcal/mol`) for bonded quartet `[i, j, k, l]`,
/// or `None` when MMFF94 omits the torsion term.
pub(crate) fn torsion_parameters(
    tables: &Tables,
    mol: &Mol,
    perception: &Perception,
    types: &[u8],
    quartet: [usize; 4],
) -> Option<[f64; 3]> {
    torsion_parameters_with_type(tables, mol, perception, types, quartet).map(|(_, coeffs)| coeffs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepare::mol::{Atom, Bond};

    fn make_mol(atoms_z: &[u8], bonds: &[(usize, usize, u8)]) -> (Mol, Perception) {
        let atoms = atoms_z
            .iter()
            .enumerate()
            .map(|(idx, &z)| Atom {
                z,
                charge: 0,
                xyz: [idx as f64, 0.0, 0.0],
            })
            .collect();
        let bonds = bonds
            .iter()
            .map(|&(a, b, order)| Bond { a, b, order })
            .collect();
        let mol = Mol::new(atoms, bonds).unwrap();
        let p = mol.perceive();
        (mol, p)
    }

    #[test]
    fn butane_exact_and_symmetry_match_mmfftor() {
        // C0-C1-C2-C3 (CR=1) and H4 on C1 (HC=5)
        let (mol, p) = make_mol(&[6, 6, 6, 6, 1], &[(0, 1, 1), (1, 2, 1), (2, 3, 1), (1, 4, 1)]);
        let types = [1u8, 1, 1, 1, 5];
        assert_eq!(
            torsion_parameters_with_type(load_tables().unwrap(), &mol, &p, &types, [0, 1, 2, 3]),
            Some((0, [0.103, 0.681, 0.332]))
        );
        assert_eq!(
            torsion_parameters_with_type(load_tables().unwrap(), &mol, &p, &types, [3, 2, 1, 0]),
            Some((0, [0.103, 0.681, 0.332]))
        );
        assert_eq!(
            torsion_parameters_with_type(load_tables().unwrap(), &mol, &p, &types, [4, 1, 2, 3]),
            Some((0, [0.639, -0.63, 0.264]))
        );
    }

    #[test]
    fn biphenyl_exocyclic_single_bond_gets_bond_type_1_while_ring_bonds_stay_aromatic() {
        // Two phenyl rings 0..6 and 6..12 joined by single bond (0, 6); all 12 carbons typed CB (37).
        let bonds = vec![
            (0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1),
            (6, 7, 2), (7, 8, 1), (8, 9, 2), (9, 10, 1), (10, 11, 2), (11, 6, 1),
            (0, 6, 1),
        ];
        let (mol, p) = make_mol(&[6; 12], &bonds);
        let types = [37u8; 12];
        // Across the exocyclic Ar-Ar single bond (0, 6): bt_jk = 1 -> 1: 37-37-37-37
        let exo = torsion_parameters_with_type(load_tables().unwrap(), &mol, &p, &types, [1, 0, 6, 7]).unwrap();
        assert_eq!(exo.0, 1);
        // Inside benzene ring across Kekule "single" bond (1, 2): MMFF aromatic -> bt_jk = 0
        let endo = torsion_parameters_with_type(load_tables().unwrap(), &mol, &p, &types, [0, 1, 2, 3]).unwrap();
        assert_eq!(endo.0, 0);
    }

    #[test]
    fn four_and_five_membered_ring_torsion_types_match_rdkit() {
        // RDKit 2025.09.4 identifies the four-membered ring and omits its all-zero term.
        let (mol4, p4) = make_mol(&[6, 6, 6, 6], &[(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)]);
        let types4 = [20u8, 20, 20, 20];
        assert_eq!(torsion_ring_size_4_or_5(&mol4, 0, 1, 2, 3), 4);
        assert_eq!(torsion_parameters_with_type(load_tables().unwrap(), &mol4, &p4, &types4, [0, 1, 2, 3]), None);

        // RDKit 2025.09.4 selects the specific four-carbon record of type 5.
        let (mol5, p5) = make_mol(
            &[6, 6, 6, 6, 6],
            &[(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 0, 1)],
        );
        let types5 = [1u8, 1, 1, 1, 1];
        assert_eq!(
            torsion_parameters_with_type(load_tables().unwrap(), &mol5, &p5, &types5, [0, 1, 2, 3]),
            Some((5, [0.144, -0.547, 1.126]))
        );
    }

    #[test]
    fn linear_sp_carbon_and_untyped_or_nonbonded_quartets_return_none() {
        // But-2-yne C0-C1#C2-C3: C1, C2 are CSP (type 4, linh=1) -> V1=V2=V3=0 -> None
        let (mol, p) = make_mol(&[6, 6, 6, 6], &[(0, 1, 1), (1, 2, 3), (2, 3, 1)]);
        let types = [1u8, 4, 4, 1];
        assert_eq!(torsion_parameters(load_tables().unwrap(), &mol, &p, &types, [0, 1, 2, 3]), None);
        // Non-bonded quartet -> None
        assert_eq!(torsion_parameters(load_tables().unwrap(), &mol, &p, &types, [0, 2, 1, 3]), None);
        // Untyped atom (0) anywhere in molecule -> None (matches MMFFMolProperties::isValid)
        assert_eq!(torsion_parameters(load_tables().unwrap(), &mol, &p, &[0, 1, 1, 1], [0, 1, 2, 3]), None);
    }
}
