//! smina / GNINA atom types, covalent radii, XS radii and the CNN ligand channel map.
//!
//! Values are GNINA v1.3.3's `atom_constants.h` table (the 28 smina atom types) and the `ligmap` stored in
//! the GNINA model metadata: ligand channels are `14 + ligmap index`.
//!
//! Hydrogens GNINA keeps (polar hydrogens, smina type `PolarHydrogen`) are in no ligmap group, so
//! libmolgrid assigns them type -1 and `CoordinateSet::mergeInto` adds the 14-channel ligand offset,
//! which lands them in channel 13 with the smina XS radius 0.37. They are part of the grid centre as well.

/// Channel GNINA's grid maker uses for ligand polar hydrogens (type -1 + 14).
pub const POLAR_H_CHANNEL: usize = 13;
/// smina `xs_radius` of `PolarHydrogen`.
pub const POLAR_H_RADIUS: f32 = 0.37;
/// First ligand channel in the 28-channel input.
pub const LIGAND_CHANNEL_BASE: usize = 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    Hydrogen,
    Carbon,
    Nitrogen,
    Oxygen,
    Sulfur,
    Phosphorus,
    Fluorine,
    Chlorine,
    Bromine,
    Iodine,
    Boron,
    /// Magnesium, Manganese, Zinc, Calcium, Iron and smina's catch-all `GenericMetal`.
    Metal,
}

/// Element -> smina base type. smina maps any element it does not know to `GenericMetal`; `Se` is declared
/// equivalent to `S`.
pub fn base_of(z: u8) -> Base {
    match z {
        1 => Base::Hydrogen,
        5 => Base::Boron,
        6 => Base::Carbon,
        7 => Base::Nitrogen,
        8 => Base::Oxygen,
        9 => Base::Fluorine,
        15 => Base::Phosphorus,
        16 | 34 => Base::Sulfur,
        17 => Base::Chlorine,
        35 => Base::Bromine,
        53 => Base::Iodine,
        _ => Base::Metal,
    }
}

/// smina `covalent_radius` (used for the geometric bond test `d < 1.1 * (r_i + r_j)`).
pub fn smina_covalent_radius(z: u8) -> f64 {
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

/// smina `ad_heteroatom` flag.
pub fn is_heteroatom(z: u8) -> bool {
    !matches!(base_of(z), Base::Hydrogen | Base::Carbon | Base::Boron)
}

/// smina `xs_radius` (the radius libmolgrid draws).
pub fn xs_radius(z: u8) -> f32 {
    match base_of(z) {
        Base::Hydrogen => POLAR_H_RADIUS,
        Base::Carbon => 1.9,
        Base::Nitrogen => 1.8,
        Base::Oxygen => 1.7,
        Base::Sulfur => 2.0,
        Base::Phosphorus => 2.1,
        Base::Fluorine => 1.5,
        Base::Chlorine => 1.8,
        Base::Bromine => 2.0,
        Base::Iodine => 2.2,
        Base::Boron => 1.92,
        Base::Metal => 1.2,
    }
}

/// Combined (receptor 0..13 + ligand 14..27) channel of a non-hydrogen ligand atom.
///
/// * `aromatic`: aromatic flag of the atom (only used for carbon)
/// * `bonded_to_hd`: some neighbour is a polar hydrogen (smina `adjust_smina_type` donor rule for N and O)
/// * `bonded_to_hetero`: some neighbour is a heteroatom (smina hydrophobic-carbon rule)
pub fn ligand_channel(z: u8, aromatic: bool, bonded_to_hd: bool, bonded_to_hetero: bool) -> usize {
    let idx = match base_of(z) {
        Base::Carbon => match (aromatic, bonded_to_hetero) {
            (false, false) => 0, // AliphaticCarbonXSHydrophobe
            (false, true) => 1,  // AliphaticCarbonXSNonHydrophobe
            (true, false) => 2,  // AromaticCarbonXSHydrophobe
            (true, true) => 3,   // AromaticCarbonXSNonHydrophobe
        },
        Base::Bromine | Base::Iodine => 4,
        Base::Chlorine => 5,
        Base::Fluorine => 6,
        Base::Nitrogen => {
            if bonded_to_hd {
                8 // NitrogenXSDonor / NitrogenXSDonorAcceptor
            } else {
                7 // Nitrogen / NitrogenXSAcceptor
            }
        }
        Base::Oxygen => {
            if bonded_to_hd {
                10 // OxygenXSDonorAcceptor / OxygenXSDonor
            } else {
                9 // Oxygen / OxygenXSAcceptor
            }
        }
        Base::Sulfur => 11, // Sulfur / SulfurAcceptor
        Base::Phosphorus => 12,
        Base::Boron | Base::Metal => 13, // GenericMetal Boron Manganese Magnesium Zinc Calcium Iron
        Base::Hydrogen => return POLAR_H_CHANNEL,
    };
    LIGAND_CHANNEL_BASE + idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channels_for_5avf_ligand_atoms() {
        // taurine: N+ with three polar H, two C next to heteroatoms, S, three O
        assert_eq!(ligand_channel(7, false, true, false), 22);
        assert_eq!(ligand_channel(6, false, false, true), 15);
        assert_eq!(ligand_channel(16, false, false, false), 25);
        assert_eq!(ligand_channel(8, false, false, true), 23);
        assert_eq!(xs_radius(7), 1.8);
        assert_eq!(xs_radius(6), 1.9);
        assert_eq!(xs_radius(16), 2.0);
        assert_eq!(xs_radius(8), 1.7);
    }

    #[test]
    fn halogen_boron_metal_and_hydrogen_channels() {
        assert_eq!(ligand_channel(9, false, false, true), 20);
        assert_eq!(ligand_channel(17, false, false, true), 19);
        assert_eq!(ligand_channel(35, false, false, true), 18);
        assert_eq!(ligand_channel(53, false, false, true), 18);
        assert_eq!(ligand_channel(15, false, false, true), 26);
        assert_eq!(ligand_channel(30, false, false, false), 27);
        assert_eq!(ligand_channel(5, false, false, false), 27);
        assert_eq!(ligand_channel(1, false, false, false), POLAR_H_CHANNEL);
        assert_eq!(xs_radius(1), 0.37);
    }
}
