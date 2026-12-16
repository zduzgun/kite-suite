//! KITE motor A koşu çekirdeği (Plan 8, DESIGN_E 3). Numba yolunun (src/kitedock) Rust karşılığı; dondurulmuş Numba
//! kodu başvurudur ve değişmez.
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
            PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rayon::prelude::*;
use std::time::Instant;

pub mod decode;
pub mod ga;
pub mod polish;
pub mod pose;
pub mod runs;
pub mod score;

fn f64v(t: &Bound<'_, PyTuple>, i: usize) -> PyResult<Vec<f64>> {
    let a: PyReadonlyArray1<f64> = t.get_item(i)?.extract()?;
    Ok(a.as_array().iter().cloned().collect())
}

fn usizev(t: &Bound<'_, PyTuple>, i: usize) -> PyResult<Vec<usize>> {
    let a: PyReadonlyArray1<i64> = t.get_item(i)?.extract()?;
    a.as_array().iter().map(|&v| usize::try_from(v).map_err(|_| PyValueError::new_err(format!("eleman {i}: negatif indeks"))))
        .collect()
}

fn i64v(t: &Bound<'_, PyTuple>, i: usize) -> PyResult<Vec<i64>> {
    let a: PyReadonlyArray1<i64> = t.get_item(i)?.extract()?;
    Ok(a.as_array().iter().cloned().collect())
}

fn f3(t: &Bound<'_, PyTuple>, i: usize) -> PyResult<[f64; 3]> {
    let v = f64v(t, i)?;
    v.try_into().map_err(|_| PyValueError::new_err(format!("eleman {i}: 3 uzunluk bekleniyordu")))
}

fn xyz_rows(a: &PyReadonlyArray2<f64>) -> PyResult<Vec<[f64; 3]>> {
    let v = a.as_array();
    if v.ncols() != 3 && v.nrows() > 0 {
        return Err(PyValueError::new_err("(N, 3) dizi bekleniyordu"));
    }
    Ok(v.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

fn f3rows(t: &Bound<'_, PyTuple>, i: usize) -> PyResult<Vec<[f64; 3]>> {
    let a: PyReadonlyArray2<f64> = t.get_item(i)?.extract()?;
    xyz_rows(&a)
}

fn irows<const K: usize>(t: &Bound<'_, PyTuple>, i: usize) -> PyResult<Vec<[usize; K]>> {
    let a: PyReadonlyArray2<i64> = t.get_item(i)?.extract()?;
    let v = a.as_array();
    if v.nrows() > 0 && v.ncols() != K {
        return Err(PyValueError::new_err(format!("eleman {i}: (N, {K}) bekleniyordu")));
    }
    v.rows().into_iter().map(|r| {
        let mut o = [0usize; K];
        for k in 0..K {
            o[k] = usize::try_from(r[k]).map_err(|_| PyValueError::new_err(format!("eleman {i}: negatif indeks")))?;
        }
        Ok(o)
    }).collect()
}

pub fn scorer_from_tuple(t: &Bound<'_, PyTuple>) -> PyResult<score::Scorer> {
    if t.len() != 36 {
        return Err(PyValueError::new_err(format!("GridScorer._args 36 eleman olmalı, {} geldi", t.len())));
    }
    let g = t.get_item(2)?;
    let garr: numpy::PyReadonlyArrayDyn<f64> = g.extract()?;
    let gshape = garr.shape().to_vec();
    if gshape.len() != 4 {
        return Err(PyValueError::new_err("ızgara (K, nx, ny, nz) olmalı"));
    }
    let grids: Vec<f64> = garr.as_array().iter().cloned().collect();
    let shape = i64v(t, 5)?;
    let ttab_a: PyReadonlyArray2<f64> = t.get_item(34)?.extract()?;
    let w = f64v(t, 35)?;
    Ok(score::Scorer {
        heavy: usizev(t, 0)?,
        cls: usizev(t, 1)?,
        grids,
        gdim: [gshape[0], gshape[1], gshape[2], gshape[3]],
        origin: f3(t, 3)?,
        h: t.get_item(4)?.extract()?,
        shape: [shape[0], shape[1], shape[2]],
        cov_lo: f3(t, 6)?,
        cov_hi: f3(t, 7)?,
        lo: f3(t, 8)?,
        hi: f3(t, 9)?,
        root_heavy: usizev(t, 10)?,
        l_acc: usizev(t, 11)?,
        l_acc_o: usizev(t, 12)?,
        l_charge: i64v(t, 13)?,
        l_nb_ptr: usizev(t, 14)?,
        l_nb_idx: usizev(t, 15)?,
        l_don: irows::<2>(t, 16)?,
        l_cho: irows::<2>(t, 17)?,
        p_xyz: f3rows(t, 18)?,
        p_charge: i64v(t, 19)?,
        p_nb_ptr: usizev(t, 20)?,
        p_nb_idx: usizev(t, 21)?,
        p_don: irows::<2>(t, 22)?,
        p_acc: usizev(t, 23)?,
        p_acc_o: usizev(t, 24)?,
        p_cho_xyz: f3rows(t, 25)?,
        p_cho_c: usizev(t, 26)?,
        eq14: usizev(t, 27)?,
        cp_m: usizev(t, 28)?,
        cp_xyz: f3rows(t, 29)?,
        clash_pairs: irows::<2>(t, 30)?,
        clash_rc: f64v(t, 31)?,
        tq: irows::<4>(t, 32)?,
        phi0: f64v(t, 33)?,
        ttab: ttab_a.as_array().iter().cloned().collect(),
        w: w.try_into().map_err(|_| PyValueError::new_err("ağırlık dizisi 9 elemanlı olmalı"))?,
    })
}

pub fn pose_from_tuple(t: &Bound<'_, PyTuple>) -> PyResult<pose::PoseArrays> {
    if t.len() != 7 {
        return Err(PyValueError::new_err("poz dizileri (xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx) olmalı"));
    }
    Ok(pose::PoseArrays {
        xyz0: f3rows(t, 0)?,
        center: f3(t, 1)?,
        order: usizev(t, 2)?,
        bond_j: usizev(t, 3)?,
        bond_k: usizev(t, 4)?,
        mv_ptr: usizev(t, 5)?,
        mv_idx: usizev(t, 6)?,
    })
}

/// Izgara ChemPLP skoru (GridScorer._args ile kurulur).
#[pyclass]
struct Scorer {
    inner: score::Scorer,
}

#[pymethods]
impl Scorer {
    #[new]
    fn new(sargs: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(Scorer { inner: scorer_from_tuple(sargs)? })
    }

    /// 11 terim (TERM_KEYS sırası).
    fn terms<'py>(&self, py: Python<'py>, xyz: PyReadonlyArray2<'py, f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = xyz_rows(&xyz)?;
        Ok(self.inner.terms(&x).to_vec().into_pyarray(py))
    }

    /// Terimlerin ardışık toplamı (ga_core._eval ile aynı).
    fn score(&self, xyz: PyReadonlyArray2<'_, f64>) -> PyResult<f64> {
        Ok(self.inner.score_seq(&xyz_rows(&xyz)?))
    }

    /// (M, N, 3) pozlarda değerlendirme başına nanosaniye (Python döngüsü dışında) ve toplamların toplamı.
    fn bench_eval(&self, batch: PyReadonlyArray3<'_, f64>) -> PyResult<(f64, f64)> {
        let v = batch.as_array();
        let (m, n) = (v.shape()[0], v.shape()[1]);
        let poses: Vec<Vec<[f64; 3]>> = (0..m).map(|i| (0..n).map(|j| [v[[i, j, 0]], v[[i, j, 1]], v[[i, j, 2]]]).collect()).collect();
        let t0 = Instant::now();
        let mut acc = 0.0;
        for p in &poses {
            acc += self.inner.score_seq(p);
        }
        let ns = t0.elapsed().as_nanos() as f64 / m.max(1) as f64;
        Ok((ns, acc))
    }
}

/// fastpose.build_xyz karşılığı; pose = (xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx).
#[pyfunction]
fn build_xyz<'py>(py: Python<'py>, pose: &Bound<'py, PyTuple>, rotvec: PyReadonlyArray1<'py, f64>,
                  trans: PyReadonlyArray1<'py, f64>, tors: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let p = pose_from_tuple(pose)?;
    let rv: [f64; 3] = rotvec.as_array().iter().cloned().collect::<Vec<_>>().try_into()
        .map_err(|_| PyValueError::new_err("rotvec 3 elemanlı olmalı"))?;
    let tr: [f64; 3] = trans.as_array().iter().cloned().collect::<Vec<_>>().try_into()
        .map_err(|_| PyValueError::new_err("trans 3 elemanlı olmalı"))?;
    let tv: Vec<f64> = tors.as_array().iter().cloned().collect();
    if tv.len() + 1 != p.mv_ptr.len() {
        return Err(PyValueError::new_err("torsiyon sayısı dönebilen bağ sayısıyla uyuşmuyor"));
    }
    let mut out = vec![[0.0f64; 3]; p.xyz0.len()];
    pose::build_xyz(&p, &rv, &tr, &tv, &mut out);
    let flat: Vec<f64> = out.iter().flat_map(|r| r.iter().cloned()).collect();
    Ok(Array2::from_shape_vec((out.len(), 3), flat).expect("şekil").into_pyarray(py))
}

fn usize_at(t: &Bound<'_, PyTuple>, i: usize) -> PyResult<usize> {
    let v: i64 = t.get_item(i)?.extract()?;
    usize::try_from(v).map_err(|_| PyValueError::new_err(format!("eleman {i}: negatif")))
}

/// GAProblem.dargs (nb_args, 20 eleman) -> DecodeArgs.
pub fn decode_from_tuple(t: &Bound<'_, PyTuple>) -> PyResult<decode::DecodeArgs> {
    if t.len() != 20 {
        return Err(PyValueError::new_err(format!("dargs 20 eleman olmalı, {} geldi", t.len())));
    }
    let pose = pose::PoseArrays {
        xyz0: f3rows(t, 0)?, center: f3(t, 1)?, order: usizev(t, 2)?, bond_j: usizev(t, 3)?, bond_k: usizev(t, 4)?,
        mv_ptr: usizev(t, 5)?, mv_idx: usizev(t, 6)?,
    };
    Ok(decode::DecodeArgs {
        pose,
        n_tors: usize_at(t, 7)?, o_acc: usize_at(t, 8)?, n_acc: usize_at(t, 9)?, o_don: usize_at(t, 10)?,
        n_don: usize_at(t, 11)?, o_hyd: usize_at(t, 12)?, n_hyd: usize_at(t, 13)?,
        acc_idx: usizev(t, 14)?, don_h: irows::<2>(t, 15)?, apolar_idx: usizev(t, 16)?,
        don_pts: f3rows(t, 17)?, acc_pts: f3rows(t, 18)?, hyd_pts: f3rows(t, 19)?,
    })
}

fn arr3<'py>(py: Python<'py>, v: Vec<f64>, a: usize, b: usize, c: usize) -> Bound<'py, numpy::PyArray3<f64>> {
    Array3::from_shape_vec((a, b, c), v).expect("şekil").into_pyarray(py)
}

/// decode_nb karşılığı: (kod, xyz (N,3), rt (4,3)). Python adı `decode`.
#[pyfunction]
#[pyo3(name = "decode")]
fn decode_chrom<'py>(py: Python<'py>, dargs: &Bound<'py, PyTuple>, chrom: PyReadonlyArray1<'py, i64>)
               -> PyResult<(i64, Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let d = decode_from_tuple(dargs)?;
    let c: Vec<i64> = chrom.as_array().iter().cloned().collect();
    let n = d.pose.xyz0.len();
    let mut out = vec![[0.0f64; 3]; n];
    let mut rt = [[0.0f64; 3]; 4];
    let (mut p, mut q, mut tors) = (Vec::new(), Vec::new(), Vec::new());
    let code = decode::decode(&c, &d, &mut out, &mut rt, &mut p, &mut q, &mut tors);
    let flat: Vec<f64> = out.iter().flat_map(|r| r.iter().cloned()).collect();
    let rtf: Vec<f64> = rt.iter().flat_map(|r| r.iter().cloned()).collect();
    Ok((code, Array2::from_shape_vec((n, 3), flat).expect("şekil").into_pyarray(py),
        Array2::from_shape_vec((4, 3), rtf).expect("şekil").into_pyarray(py)))
}

/// Tek GA koşusu (ga_core._run karşılığı, PCG64). cfg: n_islands, pop, n_ops, p_cross, p_mut, niche_rmsd.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn run_ga<'py>(py: Python<'py>, dargs: &Bound<'py, PyTuple>, sargs: &Bound<'py, PyTuple>, cfg: &Bound<'py, PyDict>,
               seed: Vec<u8>, niche_idx: PyReadonlyArray1<'py, i64>, mut_genes: PyReadonlyArray1<'py, i64>,
               alpha: PyReadonlyArray1<'py, i64>, gene_class: PyReadonlyArray1<'py, i64>, cw: PyReadonlyArray1<'py, f64>)
               -> PyResult<Bound<'py, PyDict>> {
    let d = decode_from_tuple(dargs)?;
    let s = scorer_from_tuple(sargs)?;
    let get_u = |k: &str| -> PyResult<usize> { cfg.get_item(k)?.ok_or_else(|| PyValueError::new_err(format!("cfg.{k} yok")))?.extract() };
    let get_f = |k: &str| -> PyResult<f64> { cfg.get_item(k)?.ok_or_else(|| PyValueError::new_err(format!("cfg.{k} yok")))?.extract() };
    let gc = ga::GaConfig { n_islands: get_u("n_islands")?, pop: get_u("pop")?, n_ops: get_u("n_ops")?,
                            p_cross: get_f("p_cross")?, p_mut: get_f("p_mut")?, niche_rmsd: get_f("niche_rmsd")? };
    let seed: [u8; 32] = seed.try_into().map_err(|_| PyValueError::new_err("tohum 32 bayt olmalı"))?;
    let ni: Vec<usize> = niche_idx.as_array().iter().map(|&v| v as usize).collect();
    let mg: Vec<usize> = mut_genes.as_array().iter().map(|&v| v as usize).collect();
    let al: Vec<i64> = alpha.as_array().iter().cloned().collect();
    let gcl: Vec<usize> = gene_class.as_array().iter().map(|&v| v as usize).collect();
    let cwv: Vec<f64> = cw.as_array().iter().cloned().collect();
    if cwv.len() != gc.pop {
        return Err(PyValueError::new_err("cw uzunluğu pop ile aynı olmalı"));
    }
    let pr = ga::GaProblem { d: &d, s: &s, niche_idx: &ni, mut_genes: &mg, alpha: &al, gene_class: &gcl, cw: &cwv };
    let res = ga::run(seed, &gc, &pr);
    let out = PyDict::new(py);
    out.set_item("status", res.status)?;
    if res.status != 0 {
        return Ok(out);
    }
    let np_ = gc.n_islands * gc.pop;
    let (l, k, n) = (res.len, ni.len(), d.pose.xyz0.len());
    let mut xyz = vec![0.0f64; np_ * n * 3];
    let mut buf = vec![[0.0f64; 3]; n];
    let mut rt = [[0.0f64; 3]; 4];
    let (mut p, mut q, mut tors) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..np_ {
        decode::decode(&res.chroms[i * l..(i + 1) * l], &d, &mut buf, &mut rt, &mut p, &mut q, &mut tors);
        for (j, r) in buf.iter().enumerate() {
            xyz[(i * n + j) * 3..(i * n + j) * 3 + 3].copy_from_slice(r);
        }
    }
    out.set_item("chroms", Array2::from_shape_vec((np_, l), res.chroms).expect("şekil").into_pyarray(py))?;
    out.set_item("grid_scores", res.scores.into_pyarray(py))?;
    out.set_item("rts", arr3(py, res.rts, np_, 4, 3))?;
    out.set_item("niche", arr3(py, res.niche, np_, k, 3))?;
    out.set_item("xyz", arr3(py, xyz, np_, n, 3))?;
    out.set_item("cnt", res.cnt.to_vec())?;
    out.set_item("ops", res.ops.to_vec())?;
    out.set_item("init_best", res.init_best)?;
    Ok(out)
}

/// fastlocal.nelder_mead_pose karşılığı (tek cila). x0 = [trans, rotvec, tors].
#[pyfunction]
fn refine<'py>(py: Python<'py>, pose: &Bound<'py, PyTuple>, sargs: &Bound<'py, PyTuple>, x0: PyReadonlyArray1<'py, f64>,
               max_evals: i64) -> PyResult<Bound<'py, PyDict>> {
    let p = pose_from_tuple(pose)?;
    let s = scorer_from_tuple(sargs)?;
    let x: Vec<f64> = x0.as_array().iter().cloned().collect();
    if x.len() + 1 != p.mv_ptr.len() + 6 {
        return Err(PyValueError::new_err("x0 uzunluğu 6 + torsiyon sayısı olmalı"));
    }
    let o = polish::nelder_mead(&p, &s, &x, max_evals);
    let d = PyDict::new(py);
    d.set_item("x", o.x.into_pyarray(py))?;
    d.set_item("score", o.score)?;
    d.set_item("n_evals", o.n_evals)?;
    d.set_item("restarts", o.restarts)?;
    d.set_item("hit_budget", o.hit_budget)?;
    Ok(d)
}

/// Bir vakanın koşuları (dock._run_one karşılığı): GA, aday seçimi, ızgara cilası; rayon ile `threads` iş parçacığı.
/// Dönüş koşu sırasıyla liste; her koşu status (0 ya da -1: E_NO_FIT), adaylar, sayaçlar, süreler.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dock_runs<'py>(py: Python<'py>, dargs: &Bound<'py, PyTuple>, sargs: &Bound<'py, PyTuple>, cfg: &Bound<'py, PyDict>,
                  seeds: Vec<Vec<u8>>, niche_idx: PyReadonlyArray1<'py, i64>, mut_genes: PyReadonlyArray1<'py, i64>,
                  alpha: PyReadonlyArray1<'py, i64>, gene_class: PyReadonlyArray1<'py, i64>, cw: PyReadonlyArray1<'py, f64>,
                  n_keep: usize, polish_evals: i64, threads: usize) -> PyResult<Bound<'py, PyList>> {
    let d = decode_from_tuple(dargs)?;
    let s = scorer_from_tuple(sargs)?;
    let get_u = |k: &str| -> PyResult<usize> { cfg.get_item(k)?.ok_or_else(|| PyValueError::new_err(format!("cfg.{k} yok")))?.extract() };
    let get_f = |k: &str| -> PyResult<f64> { cfg.get_item(k)?.ok_or_else(|| PyValueError::new_err(format!("cfg.{k} yok")))?.extract() };
    let gc = ga::GaConfig { n_islands: get_u("n_islands")?, pop: get_u("pop")?, n_ops: get_u("n_ops")?,
                            p_cross: get_f("p_cross")?, p_mut: get_f("p_mut")?, niche_rmsd: get_f("niche_rmsd")? };
    let seeds: Vec<[u8; 32]> = seeds.into_iter().map(|v| v.try_into().map_err(|_| PyValueError::new_err("tohum 32 bayt olmalı")))
        .collect::<PyResult<_>>()?;
    let ni: Vec<usize> = niche_idx.as_array().iter().map(|&v| v as usize).collect();
    let mg: Vec<usize> = mut_genes.as_array().iter().map(|&v| v as usize).collect();
    let al: Vec<i64> = alpha.as_array().iter().cloned().collect();
    let gcl: Vec<usize> = gene_class.as_array().iter().map(|&v| v as usize).collect();
    let cwv: Vec<f64> = cw.as_array().iter().cloned().collect();
    if cwv.len() != gc.pop {
        return Err(PyValueError::new_err("cw uzunluğu pop ile aynı olmalı"));
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build()
        .map_err(|e| PyValueError::new_err(format!("iş parçacığı havuzu: {e}")))?;
    let outs: Vec<runs::RunOut> = py.detach(|| {
        let pr = ga::GaProblem { d: &d, s: &s, niche_idx: &ni, mut_genes: &mg, alpha: &al, gene_class: &gcl, cw: &cwv };
        pool.install(|| seeds.par_iter().map(|sd| runs::one_run(*sd, &gc, &pr, n_keep, polish_evals)).collect())
    });
    let n = d.pose.xyz0.len();
    let list = PyList::empty(py);
    for o in outs {
        let r = PyDict::new(py);
        r.set_item("status", o.status)?;
        r.set_item("n_evals", o.n_evals)?;
        r.set_item("n_invalid", o.n_invalid)?;
        r.set_item("n_dup", o.n_dup)?;
        r.set_item("n_migr_dup", o.n_migr_dup)?;
        r.set_item("n_init_invalid", o.n_init_invalid)?;
        r.set_item("best_violations", o.best_violations)?;
        r.set_item("init_best", o.init_best)?;
        r.set_item("ops_by_kind", o.ops.to_vec())?;
        r.set_item("ga_best", o.ga_best)?;
        r.set_item("ga_s", o.ga_s)?;
        r.set_item("polish_s", o.polish_s)?;
        let cl = PyList::empty(py);
        for c in o.cands {
            let cd = PyDict::new(py);
            cd.set_item("rotvec", c.rotvec.to_vec().into_pyarray(py))?;
            cd.set_item("trans", c.trans.to_vec().into_pyarray(py))?;
            cd.set_item("tors", c.tors.into_pyarray(py))?;
            let flat: Vec<f64> = c.xyz.iter().flat_map(|q| q.iter().cloned()).collect();
            cd.set_item("xyz", Array2::from_shape_vec((n, 3), flat).expect("şekil").into_pyarray(py))?;
            cd.set_item("grid", c.grid)?;
            cd.set_item("ga_grid", c.ga_grid)?;
            cd.set_item("polish_evals", c.polish_evals)?;
            cd.set_item("hit_budget", c.hit_budget)?;
            cl.append(cd)?;
        }
        r.set_item("cands", cl)?;
        list.append(r)?;
    }
    Ok(list)
}

/// Kasa sürümü (Cargo.toml).
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn kite_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(build_xyz, m)?)?;
    m.add_function(wrap_pyfunction!(decode_chrom, m)?)?;
    m.add_function(wrap_pyfunction!(run_ga, m)?)?;
    m.add_function(wrap_pyfunction!(refine, m)?)?;
    m.add_function(wrap_pyfunction!(dock_runs, m)?)?;
    m.add_class::<Scorer>()?;
    Ok(())
}
