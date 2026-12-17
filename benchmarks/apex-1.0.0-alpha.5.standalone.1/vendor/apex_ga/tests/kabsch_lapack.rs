//! Same-input checks of the bit-faithful Kabsch step against the original Numba `two_pass_nb` and `np.linalg.svd`.
//! The expected values in `fixtures/mod.rs` are raw bit patterns produced by `ga_make_fixture.py`.
//! Set KITE_KABSCH_STRICT=1 to require exact two-pass parity with that reference environment.
mod fixtures;

use apex_ga::decode::two_pass;
use apex_ga::lapack_svd::svd3;
use fixtures::{KABSCH_CASES, SVD_CASES};

fn bits(v: f64) -> u64 {
    v.to_bits()
}

fn points(flat: &[u64]) -> Vec<[f64; 3]> {
    flat.chunks_exact(3).map(|c| [f64::from_bits(c[0]), f64::from_bits(c[1]), f64::from_bits(c[2])]).collect()
}

#[test]
fn svd3_equals_numpy_lapack_bit_for_bit() {
    for (case, (h, u, s, vt)) in SVD_CASES.iter().enumerate() {
        let hm = [[f64::from_bits(h[0]), f64::from_bits(h[1]), f64::from_bits(h[2])],
                  [f64::from_bits(h[3]), f64::from_bits(h[4]), f64::from_bits(h[5])],
                  [f64::from_bits(h[6]), f64::from_bits(h[7]), f64::from_bits(h[8])]];
        let (uu, ss, vv) = svd3(&hm).expect("matrix is inside the LAPACK range");
        for i in 0..9 {
            assert_eq!(bits(uu[i / 3][i % 3]), u[i], "case {case}: U[{}][{}]", i / 3, i % 3);
            assert_eq!(bits(vv[i / 3][i % 3]), vt[i], "case {case}: VT[{}][{}]", i / 3, i % 3);
        }
        for i in 0..3 {
            assert_eq!(bits(ss[i]), s[i], "case {case}: s[{i}]");
        }
    }
}

// The transform combines several floating-point reductions. Keep the absolute
// tolerance close to roundoff for these fixture coordinates, including near zero.
fn assert_transform_component(actual: f64, reference_bits: u64, strict: bool, label: &str) {
    if strict {
        assert_eq!(bits(actual), reference_bits, "{label}");
    } else {
        const ABS_TOLERANCE: f64 = 3e-14;
        let reference = f64::from_bits(reference_bits);
        assert!((actual - reference).abs() <= ABS_TOLERANCE,
                "{label}: actual {actual:.17e}, reference {reference:.17e}");
    }
}

#[test]
fn two_pass_kabsch_matches_numba() {
    let strict = std::env::var("KITE_KABSCH_STRICT").as_deref() == Ok("1");
    for (case, (p, q, r, t, used)) in KABSCH_CASES.iter().enumerate() {
        let (rr, tt, n_used) = two_pass(&points(p), &points(q));
        assert_eq!(n_used, *used, "case {case}: pairs used");
        for i in 0..9 {
            assert_transform_component(rr[i / 3][i % 3], r[i], strict, &format!("case {case}: R[{}][{}]", i / 3, i % 3));
        }
        for i in 0..3 {
            assert_transform_component(tt[i], t[i], strict, &format!("case {case}: t[{i}]"));
        }
    }
}
