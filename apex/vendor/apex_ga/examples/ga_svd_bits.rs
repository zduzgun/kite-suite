//! Bitwise comparison of `lapack_svd::svd3` and the two-pass Kabsch step with NumPy/Numba output files.
//! usage: ga_svd_bits svd DIR     (H.f64 U.f64 S.f64 VT.f64 from `ga_svd_gen.py`)
//!        ga_svd_bits kabsch DIR  (pq.f64 exp.f64 from `ga_kabsch_gen.py`)
use apex_ga::decode::kabsch;
use apex_ga::lapack_svd::svd3;
use std::fs;

fn rd(path: &str) -> Vec<f64> {
    fs::read(path).unwrap().chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [mode, dir] = &a[..] else { panic!("usage: ga_svd_bits svd|kabsch DIR") };
    if mode == "svd" {
        let (h, u, s, vt) = (rd(&format!("{dir}/H.f64")), rd(&format!("{dir}/U.f64")), rd(&format!("{dir}/S.f64")), rd(&format!("{dir}/VT.f64")));
        let n = h.len() / 9;
        let mut equal = 0;
        for k in 0..n {
            let hm = [[h[k * 9], h[k * 9 + 1], h[k * 9 + 2]], [h[k * 9 + 3], h[k * 9 + 4], h[k * 9 + 5]], [h[k * 9 + 6], h[k * 9 + 7], h[k * 9 + 8]]];
            let (uu, ss, vv) = svd3(&hm).expect("svd3");
            let ok = (0..9).all(|i| uu[i / 3][i % 3].to_bits() == u[k * 9 + i].to_bits() && vv[i / 3][i % 3].to_bits() == vt[k * 9 + i].to_bits())
                && (0..3).all(|i| ss[i].to_bits() == s[k * 3 + i].to_bits());
            equal += ok as usize;
        }
        println!("svd3 bit-identical to np.linalg.svd: {equal}/{n}");
    } else {
        let (pq, exp) = (rd(&format!("{dir}/pq.f64")), rd(&format!("{dir}/exp.f64")));
        let n = exp.len() / 15;
        let (mut pos, mut equal) = (0usize, 0usize);
        for k in 0..n {
            let m = pq[pos] as usize;
            pos += 1;
            let pts = |off: usize| -> Vec<[f64; 3]> { (0..m).map(|i| [pq[off + 3 * i], pq[off + 3 * i + 1], pq[off + 3 * i + 2]]).collect() };
            let (p, q) = (pts(pos), pts(pos + 3 * m));
            pos += 6 * m;
            let (r, t, s) = kabsch(&p, &q);
            let e = &exp[k * 15..(k + 1) * 15];
            let ok = (0..9).all(|i| r[i / 3][i % 3].to_bits() == e[i].to_bits())
                && (0..3).all(|i| t[i].to_bits() == e[9 + i].to_bits() && s[i].to_bits() == e[12 + i].to_bits());
            equal += ok as usize;
        }
        println!("kabsch (R, t, s) bit-identical to _kabsch_nb: {equal}/{n}");
    }
}
