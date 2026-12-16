//! AutoDock Vina / QuickVina 2.1 / smina / GNINA v1.3.3 X-Score (`XS`) atom types
//! and empirical physical scoring potential + analytical derivatives.
//!
//! Parameters match `gnina v1.3.3` (`--print_atom_types` / `--scoring default` / `--scoring vina`)
//! and `QuickVina 2.1` (`--help_advanced` default Vina weights):
//! - `gauss(o=0, w=0.5, c=8)`     weight `-0.035579`
//! - `gauss(o=3, w=2.0, c=8)`     weight `-0.005156`
//! - `repulsion(o=0, c=8)`        weight `+0.840245`
//! - `hydrophobic(g=0.5, b=1.5)`  weight `-0.035069`
//! - `non_dir_h_bond(g=-0.7,b=0)` weight `-0.587439`
//! - `num_tors_div`               weight `0.05846` (`E_inter / (1 + 0.05846 * N_rot)`)

pub const CUTOFF: f64 = 8.0;
pub const CUTOFF_SQ: f64 = 64.0;

pub const W_GAUSS1: f64 = -0.035579;
pub const W_GAUSS2: f64 = -0.005156;
pub const W_REPULSION: f64 = 0.840245;
pub const W_HYDROPHOBIC: f64 = -0.035069;
pub const W_HBOND: f64 = -0.587439;
pub const W_ROT: f64 = 0.05846;

pub const NUM_XS_TYPES: usize = 18;

/// Heavy-atom X-Score (`XS`) physical interaction types shared by Vina, QVina2, and GNINA v1.3.3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum XsType {
    CH = 0,     // Carbon hydrophobe (not bonded to ad_heteroatom), r = 1.90
    CP = 1,     // Carbon non-hydrophobe (bonded to ad_heteroatom), r = 1.90
    NP = 2,     // Nitrogen non-donor, non-acceptor, r = 1.80
    ND = 3,     // Nitrogen H-bond donor, r = 1.80
    NA = 4,     // Nitrogen H-bond acceptor, r = 1.80
    NDA = 5,    // Nitrogen H-bond donor + acceptor, r = 1.80
    OP = 6,     // Oxygen non-donor, non-acceptor, r = 1.70
    OD = 7,     // Oxygen H-bond donor, r = 1.70
    OA = 8,     // Oxygen H-bond acceptor, r = 1.70
    ODA = 9,    // Oxygen H-bond donor + acceptor, r = 1.70
    SP = 10,    // Sulfur (non-acceptor), r = 2.00
    SA = 11,    // Sulfur acceptor, r = 2.00
    P = 12,     // Phosphorus, r = 2.10
    FH = 13,    // Fluorine hydrophobe, r = 1.50
    ClH = 14,   // Chlorine hydrophobe, r = 1.80
    BrH = 15,   // Bromine hydrophobe, r = 2.00
    IH = 16,    // Iodine hydrophobe, r = 2.20
    MetD = 17,  // Metal donor (Mg, Mn, Zn, Ca, Fe, GenericMetal), r = 1.20 (Boron handled via BH if needed; note B has r=1.92 hydrophobe)
}

/// Note: Boron (`Z = 5`) has `xs_radius = 1.92, hydrophobe = true` in smina/GNINA `atom_constants.h`.
/// Including `BH` explicitly gives all 19 heavy XS types (`0..19`).
pub const NUM_XS_ALL: usize = 19;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AtomXs {
    CH = 0,
    CP = 1,
    NP = 2,
    ND = 3,
    NA = 4,
    NDA = 5,
    OP = 6,
    OD = 7,
    OA = 8,
    ODA = 9,
    SP = 10,
    SA = 11,
    P = 12,
    FH = 13,
    ClH = 14,
    BrH = 15,
    IH = 16,
    MetD = 17,
    BH = 18,
}

impl AtomXs {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::CH),
            1 => Some(Self::CP),
            2 => Some(Self::NP),
            3 => Some(Self::ND),
            4 => Some(Self::NA),
            5 => Some(Self::NDA),
            6 => Some(Self::OP),
            7 => Some(Self::OD),
            8 => Some(Self::OA),
            9 => Some(Self::ODA),
            10 => Some(Self::SP),
            11 => Some(Self::SA),
            12 => Some(Self::P),
            13 => Some(Self::FH),
            14 => Some(Self::ClH),
            15 => Some(Self::BrH),
            16 => Some(Self::IH),
            17 => Some(Self::MetD),
            18 => Some(Self::BH),
            _ => None,
        }
    }

    #[inline]
    pub const fn vdw_radius(self) -> f64 {
        match self {
            Self::CH | Self::CP => 1.90,
            Self::NP | Self::ND | Self::NA | Self::NDA => 1.80,
            Self::OP | Self::OD | Self::OA | Self::ODA => 1.70,
            Self::SP | Self::SA => 2.00,
            Self::P => 2.10,
            Self::FH => 1.50,
            Self::ClH => 1.80,
            Self::BrH => 2.00,
            Self::IH => 2.20,
            Self::MetD => 1.20,
            Self::BH => 1.92,
        }
    }

    #[inline]
    pub const fn is_hydrophobic(self) -> bool {
        matches!(
            self,
            Self::CH | Self::FH | Self::ClH | Self::BrH | Self::IH | Self::BH
        )
    }

    #[inline]
    pub const fn is_donor(self) -> bool {
        matches!(
            self,
            Self::ND | Self::NDA | Self::OD | Self::ODA | Self::MetD
        )
    }

    #[inline]
    pub const fn is_acceptor(self) -> bool {
        matches!(self, Self::NA | Self::NDA | Self::OA | Self::ODA | Self::SA)
    }
}

/// Covalent radius (`atom_constants.h`) used in Vina / smina `model::assign_bonds` (`1.1 * (r_i + r_j)`).
#[inline]
pub fn covalent_radius_z(z: u8) -> f64 {
    match z {
        1 => 0.37,
        5 => 0.90,
        6 => 0.77,
        7 => 0.75,
        8 => 0.73,
        9 => 0.71,
        15 => 1.06,
        16 | 34 => 1.02,
        17 => 0.99,
        35 => 1.14,
        53 => 1.33,
        12 => 1.30,
        25 => 1.39,
        30 => 1.31,
        20 => 1.74,
        26 => 1.25,
        _ => 1.75,
    }
}

/// `ad_is_heteroatom` (`atom_constants.h`): true for everything except H, C, and B.
#[inline]
pub fn is_ad_heteroatom_z(z: u8) -> bool {
    !matches!(z, 1 | 5 | 6)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UnweightedTerms {
    pub gauss1: f64,
    pub gauss2: f64,
    pub repulsion: f64,
    pub hydrophobic: f64,
    pub hbond: f64,
}

impl UnweightedTerms {
    #[inline]
    pub fn weighted_sum(&self) -> f64 {
        W_GAUSS1 * self.gauss1
            + W_GAUSS2 * self.gauss2
            + W_REPULSION * self.repulsion
            + W_HYDROPHOBIC * self.hydrophobic
            + W_HBOND * self.hbond
    }
}

#[inline]
pub fn pair_hbond_possible(a: AtomXs, b: AtomXs) -> bool {
    (a.is_donor() && b.is_acceptor()) || (a.is_acceptor() && b.is_donor())
}

#[inline]
pub fn pair_hydrophobic(a: AtomXs, b: AtomXs) -> bool {
    a.is_hydrophobic() && b.is_hydrophobic()
}

/// Evaluates unweighted Vina terms for a single heavy-atom pair `(t1, t2)` at distance `r < 8.0`.
#[inline]
pub fn eval_pair_unweighted(t1: AtomXs, t2: AtomXs, r: f64) -> UnweightedTerms {
    if r >= CUTOFF {
        return UnweightedTerms::default();
    }
    let d = r - (t1.vdw_radius() + t2.vdw_radius());
    let g1 = (-4.0 * d * d).exp();
    let u = d - 3.0;
    let g2 = (-0.25 * u * u).exp();
    let rep = if d < 0.0 { d * d } else { 0.0 };
    let hyd = if pair_hydrophobic(t1, t2) {
        if d <= 0.5 {
            1.0
        } else if d < 1.5 {
            1.5 - d
        } else {
            0.0
        }
    } else {
        0.0
    };
    let hb = if pair_hbond_possible(t1, t2) {
        if d <= -0.7 {
            1.0
        } else if d < 0.0 {
            -d / 0.7
        } else {
            0.0
        }
    } else {
        0.0
    };
    UnweightedTerms {
        gauss1: g1,
        gauss2: g2,
        repulsion: rep,
        hydrophobic: hyd,
        hbond: hb,
    }
}

/// Evaluates weighted Vina pair energy `E(r)` and radial derivative `dE / dr` for `r < 8.0`.
#[inline]
pub fn eval_pair_energy_and_deriv(t1: AtomXs, t2: AtomXs, r: f64) -> (f64, f64) {
    if r >= CUTOFF {
        return (0.0, 0.0);
    }
    let d = r - (t1.vdw_radius() + t2.vdw_radius());

    let g1 = (-4.0 * d * d).exp();
    let mut e = W_GAUSS1 * g1;
    let mut de_dr = W_GAUSS1 * (-8.0 * d * g1);

    let u = d - 3.0;
    let g2 = (-0.25 * u * u).exp();
    e += W_GAUSS2 * g2;
    de_dr += W_GAUSS2 * (-0.5 * u * g2);

    if d < 0.0 {
        e += W_REPULSION * d * d;
        de_dr += W_REPULSION * (2.0 * d);
    }

    if pair_hydrophobic(t1, t2) {
        if d <= 0.5 {
            e += W_HYDROPHOBIC;
        } else if d < 1.5 {
            e += W_HYDROPHOBIC * (1.5 - d);
            de_dr -= W_HYDROPHOBIC;
        }
    }

    if pair_hbond_possible(t1, t2) {
        if d <= -0.7 {
            e += W_HBOND;
        } else if d < 0.0 {
            e += W_HBOND * (-d / 0.7);
            de_dr += W_HBOND * (-1.0 / 0.7);
        }
    }

    (e, de_dr)
}

/// Soft positive-energy curl (`curl(e, deriv, v)` in Vina `common.h` / `grid.cpp`).
#[inline]
pub fn curl_energy_and_grad(e: &mut f64, grad: &mut [f64; 3], v: f64) {
    if *e > 0.0 && v > 0.0 {
        let tmp = v / (v + *e);
        *e *= tmp;
        let scale = tmp * tmp;
        grad[0] *= scale;
        grad[1] *= scale;
        grad[2] *= scale;
    }
}

#[inline]
pub fn curl_scalar(e: f64, v: f64) -> f64 {
    if e > 0.0 && v > 0.0 {
        e * (v / (v + e))
    } else {
        e
    }
}

/// Applies the Vina conformational-entropy divisor `1 + 0.05846 * num_tors`.
#[inline]
pub fn scale_by_torsions(inter_energy: f64, num_active_torsions: usize) -> f64 {
    inter_energy / (1.0 + W_ROT * (num_active_torsions as f64))
}
