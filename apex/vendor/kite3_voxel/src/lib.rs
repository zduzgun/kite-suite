//! Pure-Rust (`std`-only) CPU voxelizer implementing the GNINA v1.3.3 three-model
//! ensemble grid contract (`resolution = 0.5 Å`, `dimension = 23.5 Å`, `48³` spatial
//! points, `28` channels `[C, X, Y, Z]`), derived from the Apache-2.0 mathematical
//! specification of `gnina/libmolgrid` (`v0.5.5`, commit `4674cfa0835ae777c0eb9a75562bfb16e28d1bbe`)
//! and `gnina/gnina` (`v1.3.3`, commit `6fe1ce2bb9c35c8067de9f49bb9169857dfbad70`).

/// Total number of channels in the GNINA v1.3.3 default ensemble (`14` receptor + `14` ligand).
pub const CHANNELS: usize = 28;

/// Cubic spatial grid width along each Cartesian axis: `round(23.5 / 0.5) + 1 = 48`.
pub const DIM: usize = 48;

/// Grid spacing in Angstroms (`0.5 Å`).
pub const RESOLUTION: f32 = 0.5;

/// Cubic grid side length in Angstroms (`23.5 Å`).
pub const DIMENSION: f32 = 23.5;

/// Half side length (`23.5 / 2.0 = 11.75 Å`), used to shift `center` to `grid_origin`.
pub const HALF_DIMENSION: f32 = 11.75;

/// Multiplier of atomic radius (`grm = 1.0`) up to which Gaussian density applies.
pub const GAUSSIAN_RADIUS_MULTIPLE: f32 = 1.0;

/// Outer cutoff multiplier (`(1 + 2 * grm^2) / (2 * grm) = 1.5`) where quadratic tail reaches zero.
pub const FINAL_RADIUS_MULTIPLE: f32 = 1.5;

/// Total number of `f32` elements in one `[C, X, Y, Z]` tensor (`28 * 48 * 48 * 48 = 3_096_576`).
pub const TOTAL_VOXELS: usize = CHANNELS * DIM * DIM * DIM;

// Precalculated `f32` quadratic tail coefficients matching `libmolgrid::GridMaker::initialize`
// for `grm = 1.0`:
//   A = (exp(-2.0_f64) * 4.0) as f32  -> 0x3f0a9555
//   B = (-exp(-2.0_f64) * 12.0) as f32 -> 0xbfcfe000
//   C = (exp(-2.0_f64) * 9.0) as f32  -> 0x3f9be800
const QUAD_A: f32 = f32::from_bits(0x3f0a_9555);
const QUAD_B: f32 = f32::from_bits(0xbfcf_e000);
const QUAD_C: f32 = f32::from_bits(0x3f9b_e800);

/// Pre-typed atom input for voxelization.
///
/// Channel indices (`0..28`) and atomic radii (`> 0.0`, in Angstroms, incorporating any
/// external `radius_scale` which is `1.0` in all three GNINA v1.3.3 models) are supplied
/// by the caller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridAtom {
    pub xyz: [f32; 3],
    pub channel: usize,
    pub radius: f32,
}

/// Computes the minimum Cartesian corner (`grid_origin`) of the `48³` grid for `center`.
///
/// Grid coordinates along axis `a` are `origin[a] + (idx as f32) * 0.5` for `idx in 0..48`,
/// spanning `[center[a] - 11.75, center[a] + 11.75]`.
#[inline]
pub fn grid_origin(center: [f32; 3]) -> [f32; 3] {
    [
        center[0] - HALF_DIMENSION,
        center[1] - HALF_DIMENSION,
        center[2] - HALF_DIMENSION,
    ]
}

/// Flattened row-major `[C, X, Y, Z]` index into the `3_096_576`-element output buffer.
#[inline]
pub const fn voxel_offset(channel: usize, ix: usize, iy: usize, iz: usize) -> usize {
    (((channel * DIM + ix) * DIM + iy) * DIM) + iz
}

/// Voxelizes `atoms` around `center` into a newly allocated `[28, 48, 48, 48]` (`[C, X, Y, Z]`)
/// `f32` vector matching `libmolgrid::GridMaker(0.5, 23.5)` CPU forward output.
pub fn voxelize(atoms: &[GridAtom], center: [f32; 3]) -> Result<Vec<f32>, String> {
    validate_center(center)?;
    for (idx, atom) in atoms.iter().enumerate() {
        validate_atom(idx, atom)?;
    }
    let mut out = vec![0.0_f32; TOTAL_VOXELS];
    voxelize_validated(atoms, center, &mut out);
    Ok(out)
}

/// Zero-allocation variant of [`voxelize`] that clears and populates a pre-allocated buffer
/// of exact length [`TOTAL_VOXELS`] (`3_096_576`).
pub fn voxelize_into(atoms: &[GridAtom], center: [f32; 3], out: &mut [f32]) -> Result<(), String> {
    if out.len() != TOTAL_VOXELS {
        return Err(format!(
            "output buffer length mismatch: expected {TOTAL_VOXELS}, got {}",
            out.len()
        ));
    }
    validate_center(center)?;
    for (idx, atom) in atoms.iter().enumerate() {
        validate_atom(idx, atom)?;
    }
    out.fill(0.0);
    voxelize_validated(atoms, center, out);
    Ok(())
}

#[inline]
fn validate_center(center: [f32; 3]) -> Result<(), String> {
    if !center[0].is_finite() || !center[1].is_finite() || !center[2].is_finite() {
        return Err(format!(
            "grid center must contain finite coordinates, got {:?}",
            center
        ));
    }
    Ok(())
}

#[inline]
fn validate_atom(index: usize, atom: &GridAtom) -> Result<(), String> {
    if atom.channel >= CHANNELS {
        return Err(format!(
            "atom[{index}] channel {} out of range 0..{CHANNELS}",
            atom.channel
        ));
    }
    if !atom.xyz[0].is_finite() || !atom.xyz[1].is_finite() || !atom.xyz[2].is_finite() {
        return Err(format!(
            "atom[{index}] xyz must contain finite coordinates, got {:?}",
            atom.xyz
        ));
    }
    if !atom.radius.is_finite() || atom.radius <= 0.0 {
        return Err(format!(
            "atom[{index}] radius must be finite and > 0.0, got {}",
            atom.radius
        ));
    }
    Ok(())
}

/// 1D grid index half-open range `[start, end)` matching `libmolgrid::GridMaker::get_bounds_1d`.
#[inline]
fn bounds_1d(origin: f32, coord: f32, density_radius: f32) -> (usize, usize) {
    let low = coord - density_radius - origin;
    let start = if low > 0.0 {
        let idx = (low / RESOLUTION).floor();
        if idx >= DIM as f32 {
            DIM
        } else {
            idx as usize
        }
    } else {
        0
    };

    let high = coord + density_radius - origin;
    let end = if high > 0.0 {
        let idx = (high / RESOLUTION).ceil();
        if idx >= DIM as f32 {
            DIM
        } else {
            idx as usize
        }
    } else {
        0
    };

    (start, end)
}

/// Piecewise Gaussian (`d <= r`) + C¹ quadratic tail (`r < d <= 1.5 * r`) atom density
/// matching `libmolgrid::GridMaker::calc_point<false>`.
#[inline]
fn calc_point_density(ax: f32, ay: f32, az: f32, ar: f32, gx: f32, gy: f32, gz: f32) -> f32 {
    let dx = gx - ax;
    let mut rsq = dx * dx;
    let dy = gy - ay;
    rsq += dy * dy;
    let dz = gz - az;
    rsq += dz * dz;

    let dist = rsq.sqrt();
    if dist > ar * FINAL_RADIUS_MULTIPLE {
        0.0
    } else if dist <= ar * GAUSSIAN_RADIUS_MULTIPLE {
        // Matches C++ promotion in `grid_maker.cu`:
        // `float ex = -2.0 * dist * dist / (ar * ar); return exp(ex);`
        let denom = f64::from(ar * ar);
        let d64 = f64::from(dist);
        let ex = (-2.0_f64 * d64 * d64 / denom) as f32;
        f64::from(ex).exp() as f32
    } else {
        let dr = dist / ar;
        let q = (QUAD_A * dr + QUAD_B) * dr + QUAD_C;
        if q > 0.0 {
            q
        } else {
            0.0
        }
    }
}

fn voxelize_validated(atoms: &[GridAtom], center: [f32; 3], out: &mut [f32]) {
    let origin = grid_origin(center);
    const CHANNEL_STRIDE: usize = DIM * DIM * DIM;
    const X_STRIDE: usize = DIM * DIM;
    const Y_STRIDE: usize = DIM;

    for atom in atoms {
        let [ax, ay, az] = atom.xyz;
        let ar = atom.radius;
        let density_rad = ar * FINAL_RADIUS_MULTIPLE;

        let (ix_start, ix_end) = bounds_1d(origin[0], ax, density_rad);
        if ix_start >= ix_end {
            continue;
        }
        let (iy_start, iy_end) = bounds_1d(origin[1], ay, density_rad);
        if iy_start >= iy_end {
            continue;
        }
        let (iz_start, iz_end) = bounds_1d(origin[2], az, density_rad);
        if iz_start >= iz_end {
            continue;
        }

        let ch_base = atom.channel * CHANNEL_STRIDE;
        for ix in ix_start..ix_end {
            let gx = origin[0] + (ix as f32) * RESOLUTION;
            let x_base = ch_base + ix * X_STRIDE;
            for iy in iy_start..iy_end {
                let gy = origin[1] + (iy as f32) * RESOLUTION;
                let y_base = x_base + iy * Y_STRIDE;
                for iz in iz_start..iz_end {
                    let gz = origin[2] + (iz as f32) * RESOLUTION;
                    let val = calc_point_density(ax, ay, az, ar, gx, gy, gz);
                    out[y_base + iz] += val;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_atoms_returns_zero_grid_of_exact_shape() {
        let grid = voxelize(&[], [1.25, -3.5, 8.0]).expect("empty input must succeed");
        assert_eq!(grid.len(), TOTAL_VOXELS);
        assert_eq!(TOTAL_VOXELS, 28 * 48 * 48 * 48);
        assert!(grid.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rejects_invalid_channel_radius_and_non_finite_values() {
        let valid = GridAtom {
            xyz: [0.0, 0.0, 0.0],
            channel: 0,
            radius: 1.7,
        };
        assert!(voxelize(&[GridAtom { channel: 28, ..valid }], [0.0; 3]).is_err());
        assert!(voxelize(&[GridAtom { radius: 0.0, ..valid }], [0.0; 3]).is_err());
        assert!(voxelize(&[GridAtom { radius: -1.5, ..valid }], [0.0; 3]).is_err());
        assert!(voxelize(&[GridAtom { radius: f32::NAN, ..valid }], [0.0; 3]).is_err());
        assert!(
            voxelize(
                &[GridAtom {
                    xyz: [0.0, f32::INFINITY, 0.0],
                    ..valid
                }],
                [0.0; 3]
            )
            .is_err()
        );
        assert!(voxelize(&[valid], [f32::NAN, 0.0, 0.0]).is_err());
    }

    #[test]
    fn grid_origin_and_cxyz_axis_ordering_are_exact() {
        let center = [10.0_f32, -20.0_f32, 30.0_f32];
        let origin = grid_origin(center);
        assert_eq!(origin, [-1.75, -31.75, 18.25]);

        // Place an atom exactly on grid point (ix=2, iy=5, iz=9) in channel 17:
        let gx = origin[0] + 2.0 * RESOLUTION;
        let gy = origin[1] + 5.0 * RESOLUTION;
        let gz = origin[2] + 9.0 * RESOLUTION;
        let atom = GridAtom {
            xyz: [gx, gy, gz],
            channel: 17,
            radius: 0.4, // 1.5 * 0.4 = 0.6 -> covers +/-1 step along axes
        };
        let grid = voxelize(&[atom], center).unwrap();

        // At d = 0 (exact grid point), density must be exp(0) == 1.0:
        assert_eq!(grid[voxel_offset(17, 2, 5, 9)], 1.0);

        // Axis asymmetry check: (2, 5, 9) vs permuted indices must be zero in channel 17
        assert_eq!(grid[voxel_offset(17, 9, 5, 2)], 0.0);
        assert_eq!(grid[voxel_offset(17, 5, 2, 9)], 0.0);

        // Other channels are strictly untouched:
        for ch in 0..CHANNELS {
            if ch != 17 {
                assert_eq!(grid[voxel_offset(ch, 2, 5, 9)], 0.0);
            }
        }
    }

    #[test]
    fn piecewise_gaussian_to_quadratic_continuity_and_cutoff() {
        // Place atom at grid point (24, 24, 24) = (0.25, 0.25, 0.25) with radius = 1.0:
        // Along +Z:
        //   dz = 0.0 -> d = 0.0   (Gaussian peak = 1.0)
        //   dz = 0.5 -> d = 0.5   (Gaussian: exp(-0.5))
        //   dz = 1.0 -> d = 1.0=r (Transition: exp(-2.0))
        //   dz = 1.5 -> d = 1.5r  (Cutoff: 0.0)
        // Also test r = 2.0 so dz = 2.5 gives d/r = 1.25 inside quadratic tail!
        let atom = GridAtom {
            xyz: [0.25, 0.25, 0.25],
            channel: 3,
            radius: 2.0,
        };
        let grid = voxelize(&[atom], [0.0, 0.0, 0.0]).unwrap();

        let v_peak = grid[voxel_offset(3, 24, 24, 24)];
        let v_at_r = grid[voxel_offset(3, 24, 24, 28)]; // +4 steps = 2.0 A == r
        let v_quad = grid[voxel_offset(3, 24, 24, 29)]; // +5 steps = 2.5 A -> d/r = 1.25
        let v_cut = grid[voxel_offset(3, 24, 24, 30)]; // +6 steps = 3.0 A == 1.5*r -> 0.0

        assert_eq!(v_peak, 1.0);
        let expected_at_r = (-2.0_f64).exp() as f32;
        assert!((v_at_r - expected_at_r).abs() <= 1e-7);

        // At d/r = 1.25, analytical quadratic value is e^-2 * (2*1.25 - 3)^2 = 0.25 * e^-2:
        let expected_quad = (0.25_f64 * (-2.0_f64).exp()) as f32;
        assert!((v_quad - expected_quad).abs() <= 1e-7);
        assert_eq!(v_cut, 0.0);
    }

    #[test]
    fn overlapping_atoms_in_same_channel_accumulate_sum() {
        let a1 = GridAtom {
            xyz: [0.25, 0.25, 0.25],
            channel: 14,
            radius: 1.8,
        };
        let a2 = GridAtom {
            xyz: [0.75, 0.25, 0.25],
            channel: 14,
            radius: 1.9,
        };
        let g1 = voxelize(&[a1], [0.0; 3]).unwrap();
        let g2 = voxelize(&[a2], [0.0; 3]).unwrap();
        let g_both = voxelize(&[a1, a2], [0.0; 3]).unwrap();

        for idx in 0..TOTAL_VOXELS {
            assert_eq!(g_both[idx], g1[idx] + g2[idx]);
        }
    }

    #[test]
    fn far_out_of_box_atoms_do_not_panic_or_contribute() {
        let atoms = [
            GridAtom {
                xyz: [-1.0e9, 0.0, 0.0],
                channel: 0,
                radius: 2.0,
            },
            GridAtom {
                xyz: [1.0e9, -1.0e9, 1.0e9],
                channel: 27,
                radius: 2.2,
            },
            GridAtom {
                xyz: [0.0, 0.0, 11.75 + 3.01], // just outside 11.75 + 1.5*2.0 = 14.75
                channel: 5,
                radius: 2.0,
            },
        ];
        let grid = voxelize(&atoms, [0.0; 3]).unwrap();
        assert!(grid.iter().all(|&v| v == 0.0));
    }
}
