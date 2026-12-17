//! MMFF94 torsional contribution to KITE-GA, in the reference bond order.

use apex_math::ReferenceMath;
#[cfg(feature = "mmff94")]
use crate::prepare::{ligand::dihedral, mol::{Mol, Perception}};

pub(crate) const ANGLE_STEPS: usize = 360;

pub(crate) fn add_term(row: &mut [f64], phi: f64, [v1, v2, v3]: [f64; 3]) {
    for (degrees, entry) in row.iter_mut().enumerate() {
        let angle = phi + (degrees as f64).to_radians();
        let first = v1 * (1.0 + angle.reference_cos());
        let second = v2 * (1.0 - (2.0 * angle).reference_cos());
        let third = v3 * (1.0 + (3.0 * angle).reference_cos());
        *entry += 0.5 * (first + second + third);
    }
}

#[cfg(feature = "mmff94")]
pub(crate) fn build_table(
    mol: &Mol,
    perception: &Perception,
    rot_bonds: &[[usize; 2]],
    tors_heavy: &[bool],
) -> Result<Vec<f64>, String> {
    let mut table = vec![0.0; rot_bonds.len() * ANGLE_STEPS];
    if !tors_heavy.iter().any(|&is_heavy| is_heavy) {
        return Ok(table);
    }
    let types = crate::mmff_types::atom_types(mol, perception)?;
    let tables = crate::mmff_params::load_tables()?;
    // Preserve the original SDF bond insertion order. Summing by atom index
    // changes the last bits of some rows and can alter GA tie breaking.
    let mut neighbors = vec![Vec::new(); mol.atoms.len()];
    for bond in &mol.bonds {
        neighbors[bond.a].push(bond.b);
        neighbors[bond.b].push(bond.a);
    }
    for ((row, &[j, k]), &is_heavy) in table.chunks_exact_mut(ANGLE_STEPS).zip(rot_bonds).zip(tors_heavy) {
        if !is_heavy {
            continue;
        }
        for &i in neighbors[j].iter().filter(|&&i| i != k) {
            for &l in neighbors[k].iter().filter(|&&l| l != j) {
                let quartet = [i, j, k, l];
                // RDKit omits a term when none of its MMFF lookup levels supplies parameters.
                if let Some(v) = crate::mmff_params::torsion_parameters(tables, mol, perception, &types, quartet) {
                    let [a, b, c, d] = quartet.map(|atom| mol.atoms[atom].xyz);
                    add_term(row, dihedral(a, b, c, d), v);
                }
            }
        }
    }
    Ok(table)
}
