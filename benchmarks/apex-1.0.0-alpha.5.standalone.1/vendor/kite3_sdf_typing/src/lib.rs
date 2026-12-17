//! SDF ligand typing for the KITE CNN grid.
//!
//! Molecular perception and hydrogen geometry use the RDKit-based preparation
//! in apex_ga. CNN channel assignments and the voxel grid ABI are preserved.

mod sdf;
mod types;

use apex_ga::prepare::mol::{Atom, Bond, Mol};

pub use sdf::{atomic_number, parse_sdf, InAtom, InBond, Ligand};
pub use types::{ligand_channel, xs_radius, LIGAND_CHANNEL_BASE, POLAR_H_CHANNEL, POLAR_H_RADIUS};

use types::{is_heteroatom, smina_covalent_radius};

/// One typed ligand atom, ready to be voxelized: `channel` is the combined 28-channel index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TypedAtom {
    pub xyz: [f32; 3],
    pub channel: usize,
    pub radius: f32,
}

/// An atom of the prepared (GNINA-style) ligand, for diagnostics and verification.
#[derive(Clone, Debug)]
pub struct PreparedAtom {
    pub element: u8,
    pub xyz: [f64; 3],
    /// Index (in the input SDF) of the heavy atom this atom is, or the heavy parent of a polar hydrogen.
    pub parent: usize,
    pub atom_index: usize,
    pub is_hydrogen: bool,
    /// The hydrogen was added by the preparation (not present in the input file).
    pub added: bool,
    pub aromatic: bool,
    pub channel: usize,
    pub radius: f32,
}

/// The ligand as GNINA sees it after its own preparation.
#[derive(Clone, Debug)]
pub struct Prepared {
    pub atoms: Vec<PreparedAtom>,
    /// Mean of all atom coordinates (heavy + polar hydrogens), the GNINA grid centre.
    pub center: [f64; 3],
}

impl Ligand {
    fn graph(&self) -> Result<Mol, String> {
        let atoms = self.atoms.iter().map(|a| Atom {
            z: a.element,
            xyz: a.xyz,
            charge: a.charge,
        }).collect();
        let bonds = self.bonds.iter().map(|b| Bond {
            a: b.a, b: b.b, order: b.order,
        }).collect();
        Mol::new(atoms, bonds)
    }

    /// Prepare the ligand in input atom order and add polar hydrogens.
    pub fn prepare(&self) -> Result<Prepared, String> {
        if self.atoms.is_empty() {
            return Err(format!("ligand {:?} has no atoms", self.name));
        }
        let input = self.graph()?;
        let p = input.perceive();
        let n_in = input.len();
        let mol = input.with_explicit_hydrogens()?;
        // 3. keep heavy atoms and polar hydrogens (non-polar = bonded to carbon is deleted)
        let mut keep: Vec<(usize, usize, bool)> = Vec::new(); // (mol index, input parent, is_h)
        for i in 0..n_in {
            if mol.z(i) != 1 {
                keep.push((i, i, false));
                // hydrogens of this atom (explicit ones from the file and added ones), in neighbour order
                for &(h, _) in &mol.adj[i] {
                    if mol.z(h) == 1 {
                        let polar = mol.z(i) != 6;
                        if polar {
                            keep.push((h, i, true));
                        }
                    }
                }
            }
        }
        // hydrogen atoms of the input that are bonded to nothing heavy are kept as-is (isolated H)
        for i in 0..n_in {
            if mol.z(i) == 1 && mol.degree(i) == 0 {
                keep.push((i, i, true));
            }
        }
        // 4. geometric bonds among the kept atoms (smina assign_bonds), then types
        let m = keep.len();
        let pos: Vec<[f64; 3]> = keep.iter().map(|&(k, _, _)| {
            if k < n_in { self.atoms[k].xyz } else { mol.atoms[k].xyz }
        }).collect();
        let el: Vec<u8> = keep.iter().map(|&(k, _, _)| mol.atoms[k].z).collect();
        let mut bonded_hd = vec![false; m];
        let mut bonded_het = vec![false; m];
        for a in 0..m {
            for b in (a + 1)..m {
                let d2 = (0..3).map(|c| (pos[a][c] - pos[b][c]).powi(2)).sum::<f64>();
                let lim = 1.1 * (smina_covalent_radius(el[a]) + smina_covalent_radius(el[b]));
                if d2 < lim * lim {
                    if el[b] == 1 {
                        bonded_hd[a] = true;
                    }
                    if el[a] == 1 {
                        bonded_hd[b] = true;
                    }
                    if is_heteroatom(el[b]) {
                        bonded_het[a] = true;
                    }
                    if is_heteroatom(el[a]) {
                        bonded_het[b] = true;
                    }
                }
            }
        }
        let mut atoms = Vec::with_capacity(m);
        let mut sum = [0.0f64; 3];
        for (t, &(k, parent, is_h)) in keep.iter().enumerate() {
            let z = el[t];
            let aromatic = !is_h && p.aromatic_atom.get(k).copied().unwrap_or(false);
            let channel = ligand_channel(z, aromatic, bonded_hd[t], bonded_het[t]);
            let radius = xs_radius(z);
            for c in 0..3 {
                sum[c] += pos[t][c];
            }
            atoms.push(PreparedAtom {
                element: z,
                xyz: pos[t],
                parent,
                atom_index: k,
                is_hydrogen: is_h,
                added: is_h && k >= n_in,
                aromatic,
                channel,
                radius,
            });
        }
        let center = [sum[0] / m as f64, sum[1] / m as f64, sum[2] / m as f64];
        Ok(Prepared { atoms, center })
    }

    /// Per-atom perception table for diagnostics: input index, element, charge, degree, neighbours with bond
    /// orders, aromatic flag, hybridization, ring membership, implicit hydrogens added.
    pub fn debug_table(&self) -> String {
        let mol = match self.graph() {
            Ok(mol) => mol,
            Err(error) => return format!("Invalid ligand: {error}"),
        };
        let p = mol.perceive();
        let mut s = String::new();
        for i in 0..mol.atoms.len() {
            let nb: Vec<String> = mol.adj[i]
                .iter()
                .map(|&(j, b)| format!("{}{}{}", self.atoms[j].symbol, j + 1, if mol.bonds[b].order == 2 { "=" } else if mol.bonds[b].order == 3 { "#" } else { "-" }))
                .collect();
            s += &format!(
                "{:>3} {:<2} chg={:+} deg={} arom={} hyb={:?} ring={} impH={} nbrs=[{}]\n",
                i + 1,
                self.atoms[i].symbol,
                mol.atoms[i].charge,
                mol.degree(i),
                p.aromatic_atom[i] as u8,
                p.hyb[i],
                p.atom_in_ring[i] as u8,
                p.implicit_h[i],
                nb.join(" ")
            );
        }
        s
    }

    /// Typed ligand atoms (polar hydrogens included as channel 13, radius 0.37) and the GNINA grid centre.
    pub fn typed_atoms(&self) -> Result<(Vec<TypedAtom>, [f32; 3]), String> {
        let prep = self.prepare()?;
        let typed = prep
            .atoms
            .iter()
            .map(|a| TypedAtom { xyz: [a.xyz[0] as f32, a.xyz[1] as f32, a.xyz[2] as f32], channel: a.channel, radius: a.radius })
            .collect();
        let center = [prep.center[0] as f32, prep.center[1] as f32, prep.center[2] as f32];
        if !center.iter().all(|c| c.is_finite()) {
            return Err(format!("ligand {:?}: non-finite coordinates", self.name));
        }
        Ok((typed, center))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TAURINE: &str = "KITE3_Pose_1\n  KITE3_RS          3D\n\n  7  6  0  0  0  0  0  0  0  0999 V2000\n   25.4161  141.5403  146.8726 N   0  0  0  0  0  0  0  0  0  0  0  0\n   24.1631  141.5294  146.0540 C   0  0  0  0  0  0  0  0  0  0  0  0\n   23.8638  142.9235  145.5705 C   0  0  0  0  0  0  0  0  0  0  0  0\n   25.1007  143.3493  144.3991 S   0  0  0  0  0  0  0  0  0  0  0  0\n   24.6308  144.6560  143.9538 O   0  0  0  0  0  0  0  0  0  0  0  0\n   26.3089  143.3380  145.2090 O   0  0  0  0  0  0  0  0  0  0  0  0\n   24.9586  142.2674  143.4316 O   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0  0  0  0\n  2  3  1  0  0  0  0\n  3  4  1  0  0  0  0\n  4  5  2  0  0  0  0\n  4  6  2  0  0  0  0\n  4  7  1  0  0  0  0\nM  CHG  2   1   1   7  -1\nM  END\n$$$$\n";

    #[test]
    fn taurine_pose_keeps_channel_order_and_polar_hydrogens() {
        let lig = &parse_sdf(TAURINE).unwrap()[0];
        let (atoms, center) = lig.typed_atoms().unwrap();
        // 7 heavy atoms + 3 polar hydrogens on N
        assert_eq!(atoms.len(), 10);
        let channels: Vec<usize> = atoms.iter().map(|a| a.channel).collect();
        // N donor, 3x polar H (channel 13), C, C, S, O, O, O
        assert_eq!(channels, vec![22, 13, 13, 13, 15, 15, 25, 23, 23, 23]);
        assert!(atoms.iter().filter(|a| a.channel == 13).all(|a| a.radius == 0.37));
        let got = lig.prepare().unwrap();
        for (axis, coordinate) in center.into_iter().enumerate() {
            let mean = got.atoms.iter().map(|a| a.xyz[axis]).sum::<f64>() / got.atoms.len() as f64;
            assert_eq!(coordinate, mean as f32);
        }
    }
}
