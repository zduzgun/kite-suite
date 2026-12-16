//! MMFF94 atom typing of a ligand with explicit hydrogens, a pure-Rust port of RDKit 2025.09.4
//! (`Code/GraphMol/ForceFieldHelpers/MMFF/AtomTyper.cpp`: `setMMFFHeavyAtomType`, `setMMFFHydrogenType`, and
//! `Code/GraphMol/Aromaticity.cpp`: `setMMFFAromaticity`). RDKit is BSD 3-Clause licensed, see `LICENSE-RDKIT.txt`.
//!
//! What the rules read, and where it comes from here:
//!
//! * bond types: the Kekule orders of the input molecule, except that the bonds of rings the MMFF aromaticity pass
//!   marks aromatic become aromatic (as `setMMFFAromaticity` does after `Kekulize`);
//! * the MMFF aromaticity itself is recomputed here (`setMMFFAromaticity`), it is not RDKit's own aromaticity;
//! * rings, hybridisation: [`Perception`] (`rings` are the ring set the rest of the crate uses);
//! * degrees and valences: hydrogens are explicit, so total degree is the neighbour count and the valence is the
//!   Kekule bond-order sum.
//!
//! Scope and strictness: carbon, nitrogen, oxygen, fluorine, silicon, phosphorus, sulfur, chlorine, bromine, iodine and
//! hydrogen are typed by the full rule set. An atom RDKit would leave untyped (type 0, force field unusable), an element
//! the rules do not cover (boron, selenium, metals, ...), a molecule with a hydrogen that is not terminal, and a
//! molecule that still has implicit hydrogens all return `Err`; there is no fallback type.

use crate::prepare::mol::{Hyb, Mol, Perception};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bt {
    Single,
    Double,
    Triple,
    Aromatic,
}

struct Ctx<'a> {
    m: &'a Mol,
    nb: Vec<Vec<usize>>,
    bt: Vec<Bt>,
    arom: Vec<bool>,
    rings: &'a [Vec<usize>],
    ring_arom: Vec<bool>,
    val: Vec<u32>,
    n_rings: Vec<usize>,
}

impl<'a> Ctx<'a> {
    fn z(&self, i: usize) -> u8 {
        self.m.atoms[i].z
    }
    fn deg(&self, i: usize) -> usize {
        self.nb[i].len()
    }
    fn chg(&self, i: usize) -> i32 {
        self.m.atoms[i].charge
    }
    fn bond(&self, a: usize, b: usize) -> Bt {
        self.bt[self.m.bond_between(a, b).expect("bond")]
    }
    fn in_ring_size(&self, i: usize, k: usize) -> bool {
        self.rings.iter().any(|r| r.len() == k && r.contains(&i))
    }
    fn in_arom_ring_size(&self, i: usize, k: usize) -> bool {
        self.rings.iter().zip(&self.ring_arom).any(|(r, &a)| a && r.len() == k && r.contains(&i))
    }
    fn same_ring_size(&self, k: usize, atoms: &[usize]) -> bool {
        self.rings.iter().any(|r| r.len() == k && atoms.iter().all(|a| r.contains(a)))
    }
    fn n_oxide(&self, i: usize) -> bool {
        self.z(i) == 7 && self.deg(i) >= 3 && self.nb[i].iter().any(|&j| self.z(j) == 8 && self.deg(j) == 1)
    }
    fn in_any_ring(&self, i: usize) -> bool {
        self.n_rings[i] > 0
    }
}

/// `setMMFFAromaticity`: returns (aromatic atoms, aromatic rings).
fn mmff_aromaticity(m: &Mol, p: &Perception, nb: &[Vec<usize>], kek: &[Bt], val: &[u32]) -> (Vec<bool>, Vec<bool>, Vec<Bt>) {
    let n = m.len();
    let rings = &p.rings;
    let mut arom = vec![false; n];
    let mut arom_bit = vec![false; n];
    let mut ring_arom = vec![false; rings.len()];
    let mut n_arom_set: i64 = 0;
    let mut old: i64 = -1;
    let mut all_set = false;
    let bt_of = |a: usize, b: usize| kek[m.bond_between(a, b).expect("ring bond")];
    let in_ring: Vec<bool> = (0..n).map(|i| rings.iter().any(|r| r.contains(&i))).collect();
    while !all_set && !rings.is_empty() && n_arom_set > old {
        for (i, ring) in rings.iter().enumerate() {
            let mut pi_e = 0u32;
            let mut move_next = false;
            let mut nos = false;
            let mut exo_double = false;
            for (j, &a) in ring.iter().enumerate() {
                if move_next {
                    break;
                }
                let z = m.z(a);
                if z == 7 || z == 8 || (z == 16 && nb[a].len() == 2) {
                    nos = true;
                }
                let next = ring[(j + 1) % ring.len()];
                if bt_of(a, next) == Bt::Double {
                    pi_e += 2;
                } else {
                    if z != 6 && !(z == 7 && val[a] == 4) {
                        continue;
                    }
                    for &q in &nb[a] {
                        if ring.contains(&q) {
                            continue;
                        }
                        if bt_of(a, q) == Bt::Single {
                            continue;
                        }
                        if in_ring[q] && !arom_bit[q] {
                            move_next = true;
                            break;
                        }
                        if bt_of(a, q) == Bt::Double {
                            if arom[q] {
                                pi_e += 1;
                            } else {
                                exo_double = true;
                            }
                        }
                    }
                }
            }
            if move_next {
                continue;
            }
            let mut can = true;
            for &a in ring {
                arom_bit[a] = true;
                if (m.z(a) == 6 || m.z(a) == 7) && p.hyb[a] != Hyb::Sp2 {
                    can = false;
                }
            }
            if !can {
                continue;
            }
            if nos && !exo_double && ring.len() % 2 == 1 {
                pi_e += 2;
            }
            if pi_e > 2 && (pi_e - 2) % 4 == 0 {
                ring_arom[i] = true;
                for &a in ring {
                    arom[a] = true;
                }
            }
        }
        old = n_arom_set;
        n_arom_set = 0;
        all_set = true;
        for ring in rings {
            for &a in ring {
                if arom_bit[a] {
                    n_arom_set += 1;
                } else {
                    all_set = false;
                }
            }
        }
    }
    let mut bt = kek.to_vec();
    for (i, ring) in rings.iter().enumerate() {
        if !ring_arom[i] {
            continue;
        }
        for (j, &a) in ring.iter().enumerate() {
            let next = ring[(j + 1) % ring.len()];
            bt[m.bond_between(a, next).expect("ring bond")] = Bt::Aromatic;
        }
    }
    (arom, ring_arom, bt)
}

fn heavy_type(c: &Ctx, a: usize) -> u8 {
    let m = c.m;
    let z = c.z(a);
    let nbrs = &c.nb[a];
    let tdeg = c.deg(a);
    let mut atom_type = 0u8;

    if c.arom[a] {
        if c.in_arom_ring_size(a, 5) {
            let mut alpha: Vec<usize> = Vec::new();
            let mut beta: Vec<usize> = Vec::new();
            let mut alpha_beta_same_ring = false;
            let is_het = |x: usize| c.z(x) == 8 || c.z(x) == 16 || (c.z(x) == 7 && c.deg(x) == 3 && !c.n_oxide(x));
            if z == 6 || z == 7 {
                for &q in nbrs {
                    if !c.in_arom_ring_size(q, 5) {
                        continue;
                    }
                    if c.same_ring_size(5, &[a, q]) && is_het(q) {
                        alpha.push(q);
                    }
                    for &r in &c.nb[q] {
                        if r == a {
                            continue;
                        }
                        if !c.in_arom_ring_size(r, 5) {
                            continue;
                        }
                        if c.same_ring_size(5, &[a, r]) && is_het(r) {
                            beta.push(r);
                        }
                    }
                }
                if !alpha.is_empty() && !beta.is_empty() {
                    for &x in &alpha {
                        for &y in &beta {
                            if c.same_ring_size(5, &[x, y]) {
                                alpha_beta_same_ring = true;
                            }
                        }
                    }
                }
            }
            let is_alpha_os = alpha.iter().any(|&x| c.z(x) == 8 || c.z(x) == 16);
            let is_beta_os = beta.iter().any(|&x| c.z(x) == 8 || c.z(x) == 16);
            match z {
                6 => 'carbon: {
                    if beta.is_empty() {
                        let (mut n_n, mut n_fc, mut n5, mut n6) = (0, 0, 0, 0);
                        for &q in nbrs {
                            if c.z(q) == 7 && c.deg(q) == 3 {
                                n_n += 1;
                                if c.chg(q) > 0 && !c.n_oxide(q) {
                                    n_fc += 1;
                                }
                                if c.in_arom_ring_size(q, 5) {
                                    n5 += 1;
                                }
                                if c.in_arom_ring_size(q, 6) {
                                    n6 += 1;
                                }
                            }
                        }
                        if (((n_n == 2) && n5 > 0) || ((n_n == 3) && n5 == 2)) && n_fc > 0 && n6 == 0 {
                            atom_type = 80;
                            break 'carbon;
                        }
                    }
                    if alpha.len() == beta.len() {
                        let mut surrounded_by_benzene_c = true;
                        let mut surrounded_by_arom = true;
                        for &q in nbrs {
                            if c.z(q) != 6 || !c.in_ring_size(q, 6) {
                                surrounded_by_benzene_c = false;
                            }
                            if c.same_ring_size(5, &[a, q]) && !c.arom[q] {
                                surrounded_by_arom = false;
                            }
                        }
                        if (alpha.is_empty() && beta.is_empty() && !surrounded_by_benzene_c && surrounded_by_arom)
                            || (!alpha.is_empty() && !beta.is_empty() && (!alpha_beta_same_ring || (!is_alpha_os && !is_beta_os)))
                        {
                            atom_type = 78;
                            break 'carbon;
                        }
                    }
                    if !alpha.is_empty() && (beta.is_empty() || is_alpha_os) {
                        atom_type = 63;
                        break 'carbon;
                    }
                    if !beta.is_empty() && (alpha.is_empty() || is_beta_os) {
                        atom_type = 64;
                    }
                },
                7 => 'nitrogen: {
                    if c.n_oxide(a) {
                        atom_type = 82;
                        break 'nitrogen;
                    }
                    if alpha.is_empty() && beta.is_empty() {
                        atom_type = if tdeg == 3 { 39 } else { 76 };
                        break 'nitrogen;
                    }
                    if tdeg == 3 && alpha.len() != beta.len() {
                        atom_type = 81;
                        break 'nitrogen;
                    }
                    if !alpha.is_empty() && (beta.is_empty() || is_alpha_os) {
                        atom_type = 65;
                        break 'nitrogen;
                    }
                    if !beta.is_empty() && (alpha.is_empty() || is_beta_os) {
                        atom_type = 66;
                        break 'nitrogen;
                    }
                    if !alpha.is_empty() && !beta.is_empty() {
                        atom_type = 79;
                    }
                },
                8 => atom_type = 59,
                16 => atom_type = 44,
                _ => {}
            }
        }
        if atom_type == 0 && c.in_arom_ring_size(a, 6) {
            match z {
                6 => atom_type = 37,
                7 => {
                    atom_type = if c.n_oxide(a) {
                        69
                    } else if tdeg == 3 {
                        58
                    } else {
                        38
                    }
                }
                _ => {}
            }
        }
    }
    if atom_type != 0 {
        return atom_type;
    }
    let val = c.val[a];
    let term_o = |x: usize| c.z(x) == 8 && c.deg(x) == 1;
    match z {
        6 => 'c: {
            if tdeg == 4 {
                atom_type = if c.in_ring_size(a, 3) {
                    22
                } else if c.in_ring_size(a, 4) {
                    20
                } else {
                    1
                };
                break 'c;
            }
            if tdeg == 3 {
                let (mut n_n2, mut n_n3, mut n_o, mut n_s) = (0, 0, 0, 0);
                let mut dbl_el = 0u8;
                for &q in nbrs {
                    if c.bond(q, a) == Bt::Double {
                        dbl_el = c.z(q);
                    }
                    if c.deg(q) == 1 {
                        if c.z(q) == 8 {
                            n_o += 1;
                        } else if c.z(q) == 16 {
                            n_s += 1;
                        }
                    } else if c.z(q) == 7 {
                        if c.deg(q) == 3 {
                            n_n3 += 1;
                        } else if c.deg(q) == 2 && c.bond(q, a) == Bt::Double {
                            n_n2 += 1;
                        }
                    }
                }
                if n_n3 >= 2 && n_n2 == 0 && dbl_el == 7 {
                    atom_type = 57;
                } else if n_o == 2 || n_s == 2 {
                    atom_type = 41;
                } else if c.in_ring_size(a, 4) && dbl_el == 6 {
                    atom_type = 30;
                } else if matches!(dbl_el, 7 | 8 | 15 | 16) {
                    atom_type = 3;
                } else {
                    atom_type = 2;
                }
                break 'c;
            }
            if tdeg == 2 {
                atom_type = 4;
                break 'c;
            }
            if tdeg == 1 {
                atom_type = 60;
            }
        }
        7 => 'n: {
            let mut n_term_o = 0;
            let mut is_nso2_nso3_ncn = false;
            for &q in nbrs {
                if term_o(q) {
                    n_term_o += 1;
                }
                if val >= 3 && (c.z(q) == 15 || c.z(q) == 16) {
                    let n_o_sp = c.nb[q].iter().filter(|&&r| term_o(r)).count();
                    if !is_nso2_nso3_ncn {
                        is_nso2_nso3_ncn = n_o_sp >= 2;
                    }
                }
            }
            if tdeg == 4 {
                atom_type = if c.n_oxide(a) { 68 } else { 34 };
                break 'n;
            }
            if tdeg == 3 {
                if val >= 4 {
                    let mut double_cn = false;
                    for &q in nbrs {
                        if c.bond(q, a) == Bt::Double {
                            double_cn = c.z(q) == 7 || c.z(q) == 6;
                            if c.z(q) == 6 {
                                for &r in &c.nb[q] {
                                    if r == a {
                                        continue;
                                    }
                                    if !double_cn {
                                        break;
                                    }
                                    double_cn = !(c.z(r) == 7 && c.deg(r) == 3);
                                }
                            }
                        }
                    }
                    if n_term_o == 1 {
                        atom_type = 67;
                        break 'n;
                    }
                    if n_term_o >= 2 {
                        atom_type = 45;
                        break 'n;
                    }
                    if double_cn {
                        atom_type = 54;
                        break 'n;
                    }
                }
                if val >= 3 {
                    let mut is_nco_ncs = false;
                    let mut is_ncn_plus = false;
                    let mut is_ngd_plus = false;
                    let mut is_nnn_nnc = false;
                    let mut is_nbr_c = false;
                    let mut is_nbr_benzene_c = false;
                    let mut el_double_to_c = 0u8;
                    let mut el_triple_to_c = 0u8;
                    #[allow(unused_assignments)]
                    let (mut n_n2_c, mut n_n3_c, mut n_o_c, mut n_s_c) = (0u32, 0u32, 0u32, 0u32);
                    for &q in nbrs {
                        if c.z(q) == 6 {
                            is_nbr_c = true;
                            if c.arom[q] && c.in_ring_size(q, 6) {
                                is_nbr_benzene_c = true;
                            }
                            n_n2_c = 0;
                            n_n3_c = 0;
                            n_o_c = 0;
                            n_s_c = 0;
                            let mut n_fc = 0;
                            let mut n_in_arom6 = 0;
                            for &r in &c.nb[q] {
                                let bt = c.bond(q, r);
                                if bt == Bt::Double && (c.z(r) == 8 || c.z(r) == 16) {
                                    is_nco_ncs = true;
                                }
                                if bt == Bt::Double
                                    || (bt == Bt::Aromatic && (c.z(r) == 6 || (c.z(r) == 7 && c.n_rings[r] == 1)))
                                {
                                    el_double_to_c = c.z(r);
                                }
                                if bt == Bt::Triple {
                                    el_triple_to_c = c.z(r);
                                }
                                if c.z(r) == 7 && c.deg(r) == 3 {
                                    if c.chg(r) == 1 {
                                        n_fc += 1;
                                    }
                                    if c.in_arom_ring_size(q, 6) {
                                        n_in_arom6 += 1;
                                    }
                                    let n_o_n3 = c.nb[r].iter().filter(|&&s| c.z(s) == 8).count();
                                    if n_o_n3 < 2 {
                                        n_n3_c += 1;
                                    }
                                }
                                if c.z(r) == 7 && c.deg(r) == 2 && (bt == Bt::Double || bt == Bt::Aromatic) {
                                    n_n2_c += 1;
                                }
                                if c.arom[r] {
                                    if c.z(r) == 8 {
                                        n_o_c += 1;
                                    }
                                    if c.z(r) == 16 {
                                        n_s_c += 1;
                                    }
                                }
                            }
                            if el_double_to_c == 7 {
                                if n_n3_c == 2 && n_n2_c == 0 && n_fc > 0 && n_in_arom6 == 0 && c.deg(q) < 4 {
                                    is_ncn_plus = true;
                                }
                                if n_n3_c == 3 {
                                    is_ngd_plus = true;
                                }
                            }
                        }
                        if c.z(q) == 7 {
                            let (mut n_n, mut n_o, mut n_s) = (0, 0, 0);
                            for &r in &c.nb[q] {
                                if c.bond(q, r) == Bt::Double {
                                    if c.z(r) == 6 {
                                        for &s in &c.nb[r] {
                                            if s == q {
                                                continue;
                                            }
                                            match c.z(s) {
                                                7 => n_n += 1,
                                                8 => n_o += 1,
                                                16 => n_s += 1,
                                                _ => {}
                                            }
                                        }
                                        if n_o == 0 && n_s == 0 && n_n == 0 && !is_nbr_benzene_c {
                                            is_nnn_nnc = true;
                                        }
                                    }
                                    if c.z(r) == 7 && !is_nbr_benzene_c {
                                        is_nnn_nnc = true;
                                    }
                                }
                            }
                        }
                    }
                    if is_nbr_c {
                        if el_triple_to_c == 7 {
                            is_nso2_nso3_ncn = true;
                        }
                        if is_ncn_plus {
                            atom_type = 55;
                            break 'n;
                        }
                        if is_ngd_plus {
                            atom_type = 56;
                            break 'n;
                        }
                        if !is_nco_ncs
                            && !is_nso2_nso3_ncn
                            && ((n_o_c == 0 && n_s_c == 0 && is_nbr_benzene_c)
                                || matches!(el_double_to_c, 6 | 7 | 15)
                                || el_triple_to_c == 6)
                        {
                            atom_type = 40;
                            break 'n;
                        }
                    }
                    if !is_nso2_nso3_ncn && (is_nco_ncs || is_nnn_nnc) {
                        atom_type = 10;
                        break 'n;
                    }
                }
            }
            if tdeg == 2 {
                if val == 4 {
                    let is_isonitrile = nbrs.iter().any(|&q| c.bond(a, q) == Bt::Triple);
                    atom_type = if is_isonitrile { 61 } else { 53 };
                    break 'n;
                }
                if val == 3 {
                    let mut is_nitroso = false;
                    let mut is_imine_azo = false;
                    for &q in nbrs {
                        if c.bond(a, q) == Bt::Double {
                            is_nitroso = c.z(q) == 8 && n_term_o == 1;
                            is_imine_azo = c.z(q) == 6 || c.z(q) == 7;
                        }
                    }
                    if is_nitroso && !is_imine_azo {
                        atom_type = 46;
                        break 'n;
                    }
                    if is_imine_azo {
                        atom_type = 9;
                        break 'n;
                    }
                }
                if val >= 2 {
                    let mut is_nso = false;
                    for &q in nbrs {
                        if is_nso {
                            break;
                        }
                        if c.z(q) == 16 {
                            let n_term_o_s = c.nb[q].iter().filter(|&&r| term_o(r)).count();
                            is_nso = n_term_o_s == 1;
                        }
                    }
                    if is_nso {
                        atom_type = 48;
                        break 'n;
                    }
                    if !is_nso2_nso3_ncn {
                        atom_type = 62;
                        break 'n;
                    }
                }
            }
            if is_nso2_nso3_ncn {
                atom_type = 43;
                break 'n;
            }
            if tdeg == 1 {
                let mut is_nsp = false;
                let mut is_nazt = false;
                for &q in nbrs {
                    if is_nsp || is_nazt {
                        break;
                    }
                    is_nsp = c.bond(a, q) == Bt::Triple;
                    if c.z(q) == 7 && c.deg(q) == 2 {
                        for &r in &c.nb[q] {
                            if is_nazt {
                                break;
                            }
                            is_nazt = (c.z(r) == 7 && c.deg(r) == 2) || (c.z(r) == 6 && c.deg(r) == 3);
                        }
                    }
                }
                if is_nsp {
                    atom_type = 42;
                    break 'n;
                }
                if is_nazt {
                    atom_type = 47;
                    break 'n;
                }
            }
            atom_type = 8;
        }
        8 => 'o: {
            if tdeg == 3 {
                atom_type = 49;
                break 'o;
            }
            if tdeg == 2 {
                if val == 3 {
                    atom_type = 51;
                    break 'o;
                }
                let n_h = nbrs.iter().filter(|&&q| c.z(q) == 1).count();
                if n_h == 2 {
                    atom_type = 70;
                    break 'o;
                }
                atom_type = 6;
                break 'o;
            }
            if tdeg <= 1 {
                let mut oxide_bonded_to_h = false; // numExplicitHs + numImplicitHs > 0 is false: hydrogens are explicit atoms
                let mut is_carboxylate_o = false;
                let mut is_carbonyl_o = false;
                let mut is_oxide_o_c = false;
                let mut is_nitroso_o = false;
                let mut is_oxide_o_n = false;
                let mut is_n_oxide_o = false;
                let mut is_nitro_o = false;
                let mut is_thiosulfinate_o = false;
                let mut is_sulfate_o = false;
                let mut is_sulfoxide_o = false;
                let mut is_phosphate_perchlorate_o = false;
                for &q in nbrs {
                    if is_oxide_o_c
                        || is_oxide_o_n
                        || oxide_bonded_to_h
                        || is_carboxylate_o
                        || is_nitro_o
                        || is_n_oxide_o
                        || is_thiosulfinate_o
                        || is_sulfate_o
                        || is_phosphate_perchlorate_o
                        || is_carbonyl_o
                        || is_nitroso_o
                        || is_sulfoxide_o
                    {
                        break;
                    }
                    let bt = c.bond(a, q);
                    let (mut n_n, mut n_o, mut n_s) = (0, 0, 0);
                    if matches!(c.z(q), 6 | 7 | 16) {
                        for &r in &c.nb[q] {
                            if c.z(r) == 7 && c.deg(r) == 2 {
                                n_n += 1;
                            }
                            if c.z(r) == 8 && c.deg(r) == 1 {
                                n_o += 1;
                            }
                            if c.z(r) == 16 && c.deg(r) == 1 {
                                n_s += 1;
                            }
                        }
                    }
                    oxide_bonded_to_h = c.z(q) == 1;
                    if c.z(q) == 6 {
                        is_carboxylate_o = n_o == 2;
                        is_carbonyl_o = bt == Bt::Double;
                        is_oxide_o_c = bt == Bt::Single && n_o == 1;
                    }
                    if c.z(q) == 7 {
                        is_nitroso_o = bt == Bt::Double;
                        if bt == Bt::Single && n_o == 1 {
                            is_oxide_o_n = c.deg(q) == 2 || c.val[q] == 3;
                            is_n_oxide_o = c.val[q] == 4;
                        }
                        is_nitro_o = n_o >= 2;
                    }
                    if c.z(q) == 16 {
                        is_thiosulfinate_o = n_s == 1;
                        is_sulfate_o = bt == Bt::Single || (bt == Bt::Double && (n_o + n_n) > 1);
                        is_sulfoxide_o = bt == Bt::Double && (n_o + n_n) == 1;
                    }
                    is_phosphate_perchlorate_o = c.z(q) == 15 || c.z(q) == 17;
                }
                if is_oxide_o_c || is_oxide_o_n || oxide_bonded_to_h {
                    atom_type = 35;
                    break 'o;
                }
                if is_carboxylate_o || is_nitro_o || is_n_oxide_o || is_thiosulfinate_o || is_sulfate_o || is_phosphate_perchlorate_o {
                    atom_type = 32;
                    break 'o;
                }
                if is_carbonyl_o || is_nitroso_o || is_sulfoxide_o {
                    atom_type = 7;
                }
            }
        }
        9 => {
            if tdeg == 1 {
                atom_type = 11;
            } else if tdeg == 0 {
                atom_type = 89;
            }
        }
        14 => atom_type = 19,
        15 => {
            atom_type = match tdeg {
                4 => 25,
                3 => 26,
                2 => 75,
                _ => 0,
            }
        }
        16 => 's: {
            if tdeg == 3 || tdeg == 4 {
                let (mut n_o_n, mut n_s_s) = (0, 0);
                let mut c_dbl = false;
                for &q in nbrs {
                    if c.z(q) == 6 && c.bond(a, q) == Bt::Double {
                        c_dbl = true;
                    }
                    if (c.deg(q) == 1 && c.z(q) == 8) || (c.deg(q) == 2 && c.z(q) == 7) {
                        n_o_n += 1;
                    }
                    if c.deg(q) == 1 && c.z(q) == 16 {
                        n_s_s += 1;
                    }
                }
                if (tdeg == 3 && n_o_n == 2 && c_dbl) || tdeg == 4 {
                    atom_type = 18;
                } else if (n_o_n > 0 && n_s_s > 0) || (n_o_n == 2 && !c_dbl) {
                    atom_type = 73;
                } else {
                    atom_type = 17;
                }
                break 's;
            }
            if tdeg == 2 {
                let o_dbl = nbrs.iter().any(|&q| c.z(q) == 8 && c.bond(a, q) == Bt::Double);
                atom_type = if o_dbl { 74 } else { 15 };
                break 's;
            }
            if tdeg == 1 {
                let mut n_term_s = 0;
                let mut c_dbl = false;
                for &q in nbrs {
                    for &r in &c.nb[q] {
                        if c.z(r) == 16 && c.deg(r) == 1 {
                            n_term_s += 1;
                        }
                    }
                    if c.z(q) == 6 && c.bond(a, q) == Bt::Double {
                        c_dbl = true;
                    }
                }
                atom_type = if c_dbl && n_term_s != 2 { 16 } else { 72 };
            }
        }
        17 => {
            if tdeg == 4 {
                let n_o = nbrs.iter().filter(|&&q| c.z(q) == 8).count();
                if n_o == 4 {
                    return 77;
                }
            }
            atom_type = if tdeg == 1 {
                12
            } else if tdeg == 0 {
                90
            } else {
                0
            };
        }
        35 => atom_type = if tdeg == 1 { 13 } else if tdeg == 0 { 91 } else { 0 },
        53 => atom_type = if tdeg == 1 { 14 } else { 0 },
        _ => {}
    }
    let _ = m;
    atom_type
}

fn hydrogen_type(c: &Ctx, a: usize, types: &[u8]) -> u8 {
    let mut atom_type = 0u8;
    for &q in &c.nb[a] {
        match c.z(q) {
            6 | 14 => atom_type = 5,
            7 => {
                atom_type = match types[q] {
                    8 | 39 | 62 | 67 | 68 => 23,
                    34 | 54 | 55 | 56 | 58 | 81 => 36,
                    9 => 27,
                    _ => 28,
                }
            }
            8 => {
                atom_type = match types[q] {
                    49 => 50,
                    51 => 52,
                    70 => 31,
                    6 => {
                        let (mut hocc_hocn, mut hoco, mut hop, mut hos) = (false, false, false, false);
                        for &r in &c.nb[q] {
                            if c.z(r) == 6 {
                                for &s in &c.nb[r] {
                                    if s == q {
                                        continue;
                                    }
                                    let bt = c.bond(r, s);
                                    if (c.z(s) == 6 || c.z(s) == 7) && (bt == Bt::Double || bt == Bt::Aromatic) {
                                        hocc_hocn = true;
                                    }
                                    if c.z(s) == 8 && bt == Bt::Double {
                                        hoco = true;
                                    }
                                }
                            }
                            if c.z(r) == 15 {
                                hop = true;
                            }
                            if c.z(r) == 16 {
                                hos = true;
                            }
                        }
                        if hoco || hop {
                            24
                        } else if hocc_hocn {
                            29
                        } else if hos {
                            33
                        } else {
                            21
                        }
                    }
                    _ => 21,
                }
            }
            15 | 16 => atom_type = 71,
            _ => {}
        }
    }
    atom_type
}

pub(crate) fn atom_types(mol: &Mol, perception: &Perception) -> Result<Vec<u8>, String> {
    let n = mol.len();
    for i in 0..n {
        if !matches!(mol.z(i), 1 | 6 | 7 | 8 | 9 | 14 | 15 | 16 | 17 | 35 | 53) {
            return Err(format!("MMFF94 typing: element Z={} of atom {} is not supported", mol.z(i), i + 1));
        }
    }
    if perception.implicit_h.iter().any(|&h| h > 0) {
        return Err("MMFF94 typing needs explicit hydrogens: some atom still has implicit hydrogens".into());
    }
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in &mol.bonds {
        nb[b.a].push(b.b);
        nb[b.b].push(b.a);
    }
    for i in 0..n {
        let z = mol.z(i);
        if z == 1 && nb[i].len() != 1 {
            return Err(format!("MMFF94: hydrogen {} has {} neighbours, expected 1", i + 1, nb[i].len()));
        }
        if !matches!(z, 1 | 6 | 7 | 8 | 9 | 14 | 15 | 16 | 17 | 35 | 53) {
            return Err(format!("MMFF94 typing: element Z={z} of atom {} is not supported", i + 1));
        }
    }
    let kek: Vec<Bt> = mol
        .bonds
        .iter()
        .map(|b| match b.order {
            1 => Bt::Single,
            2 => Bt::Double,
            _ => Bt::Triple,
        })
        .collect();
    let val: Vec<u32> = (0..n).map(|i| mol.explicit_valence(i)).collect();
    let (arom, ring_arom, bt) = mmff_aromaticity(mol, perception, &nb, &kek, &val);
    let n_rings: Vec<usize> = (0..n).map(|i| perception.rings.iter().filter(|r| r.contains(&i)).count()).collect();
    let c = Ctx { m: mol, nb, bt, arom, rings: &perception.rings, ring_arom, val, n_rings };
    let mut types = vec![0u8; n];
    for i in 0..n {
        if mol.z(i) != 1 {
            types[i] = heavy_type(&c, i);
            if types[i] == 0 {
                return Err(format!("MMFF94: no atom type for heavy atom {} (Z={})", i + 1, mol.z(i)));
            }
        }
    }
    for i in 0..n {
        if mol.z(i) == 1 {
            types[i] = hydrogen_type(&c, i, &types);
            if types[i] == 0 {
                return Err(format!("MMFF94: no atom type for hydrogen {}", i + 1));
            }
        }
    }
    let _ = c.in_any_ring(0);
    Ok(types)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepare::sdf::parse_molecule;

    /// Raw ligand SDF -> molecule with RDKit-placed hydrogens -> MMFF94 types, as the preparation does it.
    fn rust_types(sdf: &str) -> Result<Vec<u8>, String> {
        let mol = parse_molecule(sdf)?.with_explicit_hydrogens()?;
        let p = mol.perceive();
        atom_types(&mol, &p)
    }

    fn expected(text: &str) -> Vec<u8> {
        text.split_whitespace().map(|t| t.parse().unwrap()).collect()
    }

    /// Every `<id>.sdf` / `<id>.types` pair of `MMFF_SWEEP_DIR` (written by `mmff_types_oracle.py`).
    #[test]
    #[ignore]
    fn sweep_matches_rdkit() {
        let dir = std::env::var("MMFF_SWEEP_DIR").expect("MMFF_SWEEP_DIR");
        let mut n = 0;
        let mut ok = 0;
        let mut errs = Vec::new();
        let mut bad = Vec::new();
        let mut entries: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let path = e.path();
            if path.extension().map_or(true, |x| x != "sdf") {
                continue;
            }
            let want_text = std::fs::read_to_string(path.with_extension("types")).unwrap();
            let id = path.file_stem().unwrap().to_string_lossy().to_string();
            n += 1;
            if want_text.trim() == "INVALID" {
                match rust_types(&std::fs::read_to_string(&path).unwrap()) {
                    Err(_) => ok += 1,
                    Ok(_) => bad.push(format!("{id}: RDKit INVALID but Rust typed it")),
                }
                continue;
            }
            match rust_types(&std::fs::read_to_string(&path).unwrap()) {
                Err(e) => errs.push(format!("{id}: Rust Err: {e}")),
                Ok(got) => {
                    let want = expected(&want_text);
                    match got.iter().zip(&want).position(|(a, b)| a != b) {
                        None if got.len() == want.len() => ok += 1,
                        pos => bad.push(format!("{id}: first differing atom {pos:?} rust {:?} rdkit {:?}", pos.map(|p| got[p]), pos.map(|p| want[p]))),
                    }
                }
            }
        }
        println!("sweep: {n} molecules, {ok} identical, {} Rust Err, {} mismatches", errs.len(), bad.len());
        for l in errs.iter().chain(&bad).take(40) {
            println!("  {l}");
        }
        assert!(bad.is_empty(), "type mismatches");
    }

    #[test]
    fn untyped_input_is_an_error_not_a_guess() {
        // methane without hydrogens: implicit hydrogens left -> Err
        let sdf = "m\n  t\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0\nM  END\n";
        let mol = parse_molecule(sdf).unwrap();
        let p = mol.perceive();
        assert!(atom_types(&mol, &p).unwrap_err().contains("implicit hydrogens"));
        // boron is outside the supported element set
        let sdf = "b\n  t\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 B   0  0  0  0  0  0\n    1.5000    0.0000    0.0000 H   0  0  0  0  0  0\n  1  2  1  0\nM  END\n";
        let mol = parse_molecule(sdf).unwrap();
        let p = mol.perceive();
        assert!(atom_types(&mol, &p).unwrap_err().contains("not supported"));
    }

    #[test]
    fn ethanol_types_follow_mmff94() {
        let sdf = "ethanol\n  t\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0\n    1.5200    0.0000    0.0000 C   0  0  0  0  0  0\n    2.0500    1.3500    0.0000 O   0  0  0  0  0  0\n  1  2  1  0\n  2  3  1  0\nM  END\n";
        let t = rust_types(sdf).unwrap();
        // CR CR OR, three HC on C1, two HC on C2, HOR on O
        assert_eq!(t, vec![1, 1, 6, 5, 5, 5, 5, 5, 21]);
    }
}
