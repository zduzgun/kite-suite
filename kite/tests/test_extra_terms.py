"""Plan 4 Görev 5: son sıralama için ek terimler (extra_terms).

Küresel ligand gerilimi (Wallace ve ark. 2025, StrainRelief, denklem 1 ve 2; Gu ve ark. 2021) iki enerji modeliyle:
RDKit MMFF94 ve AIMNet2 (Anstine ve ark. 2025). AutoDock4 desolvasyonu (Huey ve ark. 2007, s. 1146 denklem 2,
s. 1147 denklem 4 ve Tablo 1)."""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.errors import KiteError
from kitedock.ligand import Ligand

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "src/kitedock/data/ad4_desolv_huey2007.json"
K3_RUNS = evalkit.ROOT / "artifacts/20261004T202817Z_k3/runs"
MODELS = ("mmff", "aimnet2")


def _lig(smi):
    return Ligand.from_mol(Chem.MolFromSmiles(smi))


def _set_dihedral(lig, target_deg):
    """Tek dönebilen bağlı ligandda dihedrali (tors_ref dörtlüsü) hedef açıya getiren poz."""
    cur = float(lig.dihedrals(lig.xyz0)[0])
    return lig.build(np.zeros(3), np.zeros(3), [math.radians(target_deg) - cur])


def _pdbqt(serial, ad, q, xyz=(0.0, 0.0, 0.0), charge_col=True):
    x, y, z = xyz
    line = f"ATOM  {serial:5d} {ad[0]:<4s} UNL     1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00    "
    return line + (f"{q:+6.3f} {ad:<2s}" if charge_col else "")


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------- küresel gerilim ----------------
@pytest.mark.parametrize("model", MODELS)
def test_strain_global_nonneg(model, tmp_path):
    """Küçük moleküllerde gevşetilmiş poz enerjisi, 20 konformerli referans minimumundan en çok 0,1 kcal/mol aşağıda
    olabilir (negatifse referans araması eksik demektir). strain() tanım gereği >= 0 ve önbellek ikinci çağrıda okunur."""
    from kitedock import extra_terms as X
    em = X.EnergyModel(model)
    rows = []
    for smi in ("CCO", "CCCC", "CC(=O)Nc1ccc(O)cc1", "OC(=O)c1ccccc1C"):
        lig = _lig(smi)
        ref = X.reference_energy(lig, model, cache_dir=tmp_path)
        files = list(tmp_path.glob(f"*_{model}.json"))
        assert files and all(json.loads(f.read_text())["params"]["model"] == em.ident for f in files)
        assert X.reference_energy(lig, model, cache_dir=tmp_path) == ref           # önbellekten
        poses = [lig.xyz0]
        if lig.rot_bonds:
            poses.append(lig.build(np.zeros(3), np.zeros(3), np.full(len(lig.rot_bonds), 2.0)))
        for x in poses:
            _, e_pose = em.relax(lig.mol, x, X.POSE_MAX_STEPS, fmax=X.POSE_FMAX)
            s = X.strain(lig, x, model, cache_dir=tmp_path)
            rows.append((smi, round(e_pose - ref, 4), round(s, 4)))
            assert e_pose - ref >= -0.1, (smi, e_pose - ref)
            assert s >= 0.0 and s == pytest.approx(max(0.0, e_pose - ref), abs=1e-9)
    print(model, rows)


@pytest.mark.parametrize("model", MODELS)
def test_strain_butane_eclipsed(model, tmp_path):
    """n-bütan: tam örtüşmüş (C-C-C-C 0°) pozun gerilimi çapraz (anti, 180°) pozunkinden büyük."""
    from kitedock import extra_terms as X
    lig = _lig("CCCC")
    assert len(lig.rot_bonds) == 1
    ecl = X.strain(lig, _set_dihedral(lig, 0.0), model, cache_dir=tmp_path)
    anti = X.strain(lig, _set_dihedral(lig, 180.0), model, cache_dir=tmp_path)
    print(model, "eclipsed", ecl, "anti", anti)
    assert ecl > anti + 1.0


@pytest.mark.parametrize("model", MODELS)
def test_reference_includes_nonconverged(model, tmp_path, monkeypatch):
    """Kontrolcü kararı (düzeltme turu 2): yakınsamayan konformerin son enerjisi de referans minimumuna girer ve
    önbellekte tanı olarak sayılır; hepsi yakınsamasa da referans tanımlıdır. Sonlu olmayan enerji ve diğer
    KiteError'lar E_STRAIN olarak düşer."""
    from kitedock import extra_terms as X
    lig = _lig("CC(=O)Nc1ccc(O)cc1")
    real = X.EnergyModel.relax
    calls = []

    def flaky(self, mol, xyz, max_steps, fmax=X.CONF_FMAX):
        calls.append(1)
        x, e = real(self, mol, xyz, max_steps, fmax=fmax)
        if len(calls) % 3 == 1:                      # konformer 0, 3, 6, ... yakınsamamış sayılır
            low = e - 100.0 if len(calls) == 1 else e   # konformer 0: yakınsamamış ama en düşük son enerji
            raise X.NotConverged("deneme: yakınsamadı", xyz=x, energy=low, fmax=99.0)
        return x, e

    monkeypatch.setattr(X.EnergyModel, "relax", flaky)
    ref = X.reference_energy(lig, model, cache_dir=tmp_path / "a")
    d = json.loads(next((tmp_path / "a").glob("*.json")).read_text())
    assert d["n_embedded"] == 20 and d["n_nonconverged"] == 7 and d["n_converged"] == 13
    assert sorted(map(int, d["nonconverged"])) == list(range(0, 20, 3))
    assert sorted(map(int, d["energies"])) == list(range(20))
    assert ref == d["e_ref"] == min(d["energies"].values()) == d["energies"]["0"]

    def never(self, mol, xyz, max_steps, fmax=X.CONF_FMAX):
        x = np.asarray(xyz, dtype=np.float64)
        raise X.NotConverged("deneme: yakınsamadı", xyz=x, energy=self.energy(mol, x), fmax=99.0)
    monkeypatch.setattr(X.EnergyModel, "relax", never)
    ref_b = X.reference_energy(lig, model, cache_dir=tmp_path / "b")
    d = json.loads(next((tmp_path / "b").glob("*.json")).read_text())
    assert d["n_nonconverged"] == 20 and d["n_converged"] == 0 and math.isfinite(ref_b)

    for exc in (X.NotConverged("enerji yok", energy=float("nan")), KiteError("E_STRAIN", "sonlu olmayan enerji")):
        def broken(self, mol, xyz, max_steps, fmax=X.CONF_FMAX, exc=exc):
            raise exc
        monkeypatch.setattr(X.EnergyModel, "relax", broken)
        with pytest.raises(KiteError) as e:
            X.reference_energy(lig, model, cache_dir=tmp_path / "c")
        assert e.value.code == "E_STRAIN"
    assert not list((tmp_path / "c").glob("*.json"))


def test_aimnet_api_guard(monkeypatch):
    """aimnet 0.2.0 geçici çözümleri: sürüm ya da özel öznitelik (_nblist.max_neighbors) değişirse E_AIMNET_API."""
    import aimnet
    from kitedock import extra_terms as X
    calc = X._aimnet_calculator()
    assert len(X._aimnet020_nblists(calc)) >= 1

    class Fake:
        pass
    with pytest.raises(KiteError) as e:
        X._aimnet020_nblists(Fake())
    assert e.value.code == "E_AIMNET_API"
    monkeypatch.setattr(aimnet, "__version__", "0.3.0")
    with pytest.raises(KiteError) as e:
        X._aimnet020_nblists(calc)
    assert e.value.code == "E_AIMNET_API"


def test_aimnet_charged():
    """Asetat ve metilamonyum: toplam yük formal yüklerin toplamı; enerji ve gevşetme sonlu."""
    from kitedock import extra_terms as X
    em = X.EnergyModel("aimnet2")
    for smi, q in (("CC(=O)[O-]", -1), ("C[NH3+]", 1)):
        lig = _lig(smi)
        assert X.total_charge(lig.mol) == q
        e = em.energy(lig.mol, lig.xyz0)
        _, e2 = em.relax(lig.mol, lig.xyz0, X.CONF_MAX_STEPS)
        assert math.isfinite(e) and math.isfinite(e2) and e2 <= e + 1e-6, (smi, e, e2)


def test_aimnet_weights_sha(tmp_path, monkeypatch):
    """Ağırlık dosyası SHA256'sı kodda sabit ve aimnet 0.2.0 model kaydıyla aynı; bozuk ya da eksik dosya
    E_AIMNET_WEIGHTS verir (indirme yapılmaz)."""
    import yaml
    import aimnet.calculators
    from kitedock import extra_terms as X
    assert evalkit.sha256(X.AIMNET_WEIGHTS) == X.AIMNET_SHA256
    reg = yaml.safe_load((Path(aimnet.calculators.__file__).parent / "model_registry.yaml").read_text())
    assert reg["aliases"]["aimnet2"] == X.AIMNET_MODEL_KEY
    assert reg["models"][X.AIMNET_MODEL_KEY]["sha256"] == X.AIMNET_SHA256
    assert reg["models"][X.AIMNET_MODEL_KEY]["file"] == X.AIMNET_WEIGHTS.name
    bad = tmp_path / X.AIMNET_WEIGHTS.name
    shutil.copyfile(X.AIMNET_WEIGHTS, bad)
    with bad.open("r+b") as f:
        f.seek(1000)
        b = f.read(1)
        f.seek(1000)
        f.write(bytes([b[0] ^ 0xFF]))
    for path in (bad, tmp_path / "yok.pt"):
        monkeypatch.setattr(X, "AIMNET_WEIGHTS", path)
        with pytest.raises(KiteError) as e:
            X.EnergyModel("aimnet2").energy(_lig("CCO").mol, _lig("CCO").xyz0)
        assert e.value.code == "E_AIMNET_WEIGHTS"


# ---------------- AD4 desolvasyon ----------------
def test_desolv_pair_formula(tmp_path):
    """İki atomlu sentetik sistem: ligand C (q = +0,1), protein OA (q = -0,4), r = 3 Å; denklem 2 ve 4 elle."""
    from kitedock import extra_terms as X
    lig = _write(tmp_path / "lig.pdbqt", [_pdbqt(1, "C", 0.1)])
    rec = _write(tmp_path / "rec.pdbqt", [_pdbqt(1, "OA", -0.4, (3.0, 0.0, 0.0))])
    d = X.Desolvation(rec, lig)
    s_c = -0.00143 + 0.01097 * 0.1
    s_o = -0.00251 + 0.01097 * 0.4
    v_c = 4.0 / 3.0 * math.pi * 2.00 ** 3
    v_o = 4.0 / 3.0 * math.pi * 1.60 ** 3
    expected = (s_c * v_o + s_o * v_c) * math.exp(-9.0 / (2.0 * 3.5 ** 2))
    assert d.value(np.zeros((1, 3))) == pytest.approx(expected, rel=1e-12, abs=1e-15)
    # bağlam ve compute
    ctx = X.Context(None, desolv=d)
    assert X.compute(("desolv",), ctx, np.zeros((1, 3))) == {"desolv": pytest.approx(expected, rel=1e-12)}
    with pytest.raises(NotImplementedError, match="5b"):
        X.compute(("elec",), ctx, np.zeros((1, 3)))
    with pytest.raises(ValueError):
        X.compute(("vina",), ctx, np.zeros((1, 3)))
    # ligand atom sırası: PDBQT atomu n -> KITE atomu order[n]
    lig2 = _write(tmp_path / "lig2.pdbqt", [_pdbqt(1, "C", 0.1), _pdbqt(2, "HD", 0.2)])
    d2 = X.Desolvation(rec, lig2, order=[1, 0])
    xyz = np.array([[50.0, 0.0, 0.0], [0.0, 0.0, 0.0]])      # KITE atomu 1 = PDBQT C
    s_h = 0.00051 + 0.01097 * 0.2
    far = s_h * v_o * math.exp(-47.0 ** 2 / (2.0 * 3.5 ** 2))   # H hacimsiz, yalnız S tarafı
    assert d2.value(xyz) == pytest.approx(expected + far, rel=1e-12)


def test_desolv_receptor_charges_absent(tmp_path):
    """Kontrolcü kararı (düzeltme turu 1): bütün reseptör yükleri 0 ise receptor_charges_absent True ve S_j = ASP_j;
    bazı yükler sıfır değilse yükler kullanılır (S_j = ASP_j + QASP |q_j|), bayrak False. Ligand tarafı iki dalda aynı."""
    from kitedock import extra_terms as X
    lig = _write(tmp_path / "lig.pdbqt", [_pdbqt(1, "C", 0.1)])
    zero = _write(tmp_path / "rz.pdbqt", [_pdbqt(1, "OA", 0.0, (3.0, 0.0, 0.0)), _pdbqt(2, "N", 0.0, (0.0, 3.0, 0.0))])
    some = _write(tmp_path / "rs.pdbqt", [_pdbqt(1, "OA", -0.4, (3.0, 0.0, 0.0)), _pdbqt(2, "N", 0.0, (0.0, 3.0, 0.0))])
    dz, ds = X.Desolvation(zero, lig), X.Desolvation(some, lig)
    assert dz.receptor_charges_absent is True and ds.receptor_charges_absent is False
    s_c = -0.00143 + 0.01097 * 0.1
    assert dz.lig_S[0] == pytest.approx(s_c) and ds.lig_S[0] == pytest.approx(s_c)
    assert list(dz.rec_S) == pytest.approx([-0.00251, -0.00162])
    assert list(ds.rec_S) == pytest.approx([-0.00251 + 0.01097 * 0.4, -0.00162])
    v_c = 4.0 / 3.0 * math.pi * 2.0 ** 3
    v = [4.0 / 3.0 * math.pi * 1.60 ** 3, 4.0 / 3.0 * math.pi * 1.75 ** 3]
    g = math.exp(-9.0 / (2.0 * 3.5 ** 2))
    for d in (dz, ds):
        exp = sum((s_c * v[k] + d.rec_S[k] * v_c) * g for k in range(2))
        assert d.value(np.zeros((1, 3))) == pytest.approx(exp, rel=1e-12)
    assert ds.value(np.zeros((1, 3))) > dz.value(np.zeros((1, 3)))


def test_desolv_missing_charge_raises(tmp_path):
    """Yük sütunu eksik ya da boş PDBQT ve tanınmayan AD tipi KiteError verir (sıfır sayılmaz); kaynakta olmayan
    tanınmış tipler (F, Zn) altı tipin ortalama ASP'sini alır ve hacimsizdir."""
    from kitedock import extra_terms as X
    rec = _write(tmp_path / "rec.pdbqt", [_pdbqt(1, "OA", -0.4, (3.0, 0.0, 0.0))])
    lig_nocol = _write(tmp_path / "a.pdbqt", [_pdbqt(1, "C", 0.1, charge_col=False)])
    lig_blank = _write(tmp_path / "b.pdbqt", [_pdbqt(1, "C", 0.1)[:70] + "       C "])
    rec_blank = _write(tmp_path / "c.pdbqt", [_pdbqt(1, "OA", 0.0)[:70] + "       OA"])
    lig_ok = _write(tmp_path / "d.pdbqt", [_pdbqt(1, "C", 0.1)])
    for r, l in ((rec, lig_nocol), (rec, lig_blank), (rec_blank, lig_ok)):   # boş sütun eksik sayılır (0,000 değil)
        with pytest.raises(KiteError) as e:
            X.Desolvation(r, l)
        assert e.value.code == "E_PDBQT_CHARGE"
    for bad in ("Xx", "G0"):
        with pytest.raises(KiteError) as e:
            X.Desolvation(rec, _write(tmp_path / f"{bad}.pdbqt", [_pdbqt(1, bad, 0.1)]))
        assert e.value.code == "E_AD_TYPE"
    d = X.Desolvation(_write(tmp_path / "zn.pdbqt", [_pdbqt(1, "Zn", 2.0)]), _write(tmp_path / "f.pdbqt", [_pdbqt(1, "F", -0.2)]))
    mean = (-0.00143 - 0.00052 - 0.00162 - 0.00251 + 0.00051 - 0.00214) / 6.0
    assert d.lig_S[0] == pytest.approx(mean + 0.01097 * 0.2) and d.lig_V[0] == 0.0
    assert d.rec_S[0] == pytest.approx(mean + 0.01097 * 2.0) and d.rec_V[0] == 0.0
    assert d.value(np.zeros((1, 3))) == 0.0


def test_desolv_json_matches_source():
    """Tablo 1 (s. 1147) ASP değerleri, QASP 0,01097, σ 3,5 Å (s. 1147) ve temas yarıçapları (s. 1147); modül sabitleri
    JSON'dan okunur."""
    from kitedock import extra_terms as X
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    asp = {k: v["asp"] for k, v in d["ASP"]["values"].items()}
    assert asp == {"C": -0.00143, "A": -0.00052, "N": -0.00162, "O": -0.00251, "H": 0.00051, "S": -0.00214}
    assert d["ASP"]["page"] == 1147 and d["QASP"]["page"] == 1147 and d["sigma_A"]["page"] == 1147
    assert d["equation_2"]["page"] == 1146 and d["equation_4"]["page"] == 1147
    assert d["QASP"]["value"] == 0.01097 and d["sigma_A"]["value"] == 3.5
    assert d["contact_radius_A"]["values"] == {"C": 2.0, "A": 2.0, "N": 1.75, "O": 1.6, "S": 2.0}
    assert X.ASP == asp and X.QASP == 0.01097 and X.SIGMA == 3.5
    assert X.ASP_OTHER == pytest.approx(sum(asp.values()) / 6.0)
    assert X.RADIUS == d["contact_radius_A"]["values"]
    assert X.AD_DESOLV_TYPE == {"C": "C", "A": "A", "N": "N", "NA": "N", "OA": "O", "HD": "H", "S": "S", "SA": "S"}


def test_desolv_cutoff_effect():
    """SOURCE_GAP kesimi (R_CUT): gerçek tune vakasında kesimli değer, tüm reseptör atomları üzerinden toplamla 1e-6
    içinde (K3 pozları, ligand-PDBQT atom eşlemesi lig.pdbqt_order)."""
    from kitedock import extra_terms as X
    ident = evalkit.load_ids("tune")[0]
    c = evalkit.load_case(ident)
    lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
    d = X.Desolvation.from_case(c, lig)
    assert len(d.order) == len(d.lig_S) and np.array_equal(d.order, lig.pdbqt_order)
    assert d.receptor_charges_absent is True        # hazırlanmış reseptörlerde yük yok (kuyruk işi 015)
    poses = []
    z = [a.GetAtomicNum() for a in lig.mol.GetAtoms()]
    for sd in sorted((K3_RUNS / ident).glob("s*/poses.sdf"))[:1]:
        for m in Chem.SDMolSupplier(str(sd), removeHs=False, sanitize=False):
            assert [a.GetAtomicNum() for a in m.GetAtoms()] == z
            poses.append(m.GetConformer().GetPositions())
    assert poses
    worst = 0.0
    for x in poses:
        xl = np.asarray(x)[d.order]
        r2 = np.sum((xl[:, None, :] - d.rec_xyz[None, :, :]) ** 2, axis=2)
        full = float(np.sum((d.lig_S[:, None] * d.rec_V[None, :] + d.rec_S[None, :] * d.lig_V[:, None])
                            * np.exp(-r2 / (2.0 * X.SIGMA ** 2))))
        worst = max(worst, abs(d.value(x) - full))
    print("R_CUT", X.R_CUT, "poz", len(poses), "en büyük fark", worst)
    assert worst < 1e-6
