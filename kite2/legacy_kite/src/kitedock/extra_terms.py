"""Son sıralama için ek terimler (Plan 4 Görev 5): küresel ligand gerilimi ve AutoDock4 desolvasyonu.

Bu terimler GA'ya ve cilaya girmez; yalnız son pozlarda hesaplanır, sıralamaya `ScoreConfig.rank_weights` ile girer
(Görev 6 ila 9). Elektrostatik ("elec") Görev 5b'nin işidir.

Küresel gerilim (Wallace ve ark. 2025, StrainRelief, arXiv el yazması s. 2 denklem 1, s. 4 denklem 2, s. 15 ve 16
protokol; Gu ve ark. 2021 yalnız torsiyon tabanlı gerilimi tartışır, küresel tanımı vermez):
    strain = E(gevşetilmiş poz) - E_ref,  E_ref = min(min E(20 gevşetilmiş serbest konformer), E(gevşetilmiş poz))
Kontrolcü kararı (05.10.2026): referans minimumuna gevşetilmiş pozun kendisi de girer, bu yüzden strain >= 0. Wallace
s. 15 adım 3 de yerleştirilmiş pozu küresel arama kümesine katar (orada sıkı ölçütle küçültülmüş haliyle; burada
gevşek küçültülmüş haliyle). Konformerler RDKit ETKDGv3, tohum 20261009. Kontrolcü kararı (düzeltme turu 2):
referans, BÜTÜN gevşetilmiş konformerlerin son enerjilerinin (yakınsamış ya da 250 adımda yakınsamamış) ve
gevşetilmiş pozun minimumudur; yakınsamamış gevşetmenin son enerjisi gerçek bir geometrinin enerjisidir ve o
konformerin minimumu için üst sınırdır. Yakınsamayan konformerler yalnız tanı olarak sayılır; E_STRAIN yalnız sonlu
olmayan enerjide ya da küçültme hatasında. Referans ligand başına önbellekte
(`~/kite_wsl/cache/strain/<ligand SHA>_<model>.json`). Bir ligand içinde konformer referansı sabittir: ligand içi poz
sıralaması ondan etkilenmez (yalnız min(E_ref, E_poz) kırpması ve ligandlar arası düzey etkilenir). Pozun kendi
gevşetmesi sınır adımda gevşek ölçütü sağlamazsa brief gereği E_STRAIN kalır.

Gevşek poz ölçütü (0,50 eV/Å) pozun bağ uzunluğu ve açı artığını büyük ölçüde bırakır; küçük moleküllerde bile gerilim
birkaç kcal/mol çıkar (anti n-bütan 4 ila 6). Kontrolcü kararı (düzeltme turu 1): değişiklik yok; bir ligandın bütün
KITE pozları aynı bağ ve açı geometrisini (xyz0) paylaştığından bu kayma ligand içi sıralamada büyük ölçüde sadeleşir.

Enerji modelleri: "mmff" (RDKit MMFF94; Halgren 1996 bölüm I işlevsel biçim, parametreler RDKit uygulamasından,
SOURCE_GAP) ve "aimnet2" (Anstine, Zubatyuk, Isayev, Chem Sci 2025, 16:10228; aimnet 0.2.0 paketi, model
aimnet2-wb97m-d3_0, ağırlık SHA256'sı sabit). Küçültme iki modelde de scipy L-BFGS-B; AIMNet2 gradyanı torch autograd.

AutoDock4 desolvasyonu (Huey ve ark. 2007): denklem 2 (s. 1146) desolvasyon terimi, denklem 4 ve Tablo 1 (s. 1147).
Değer W_sol ağırlığı olmadan döner (ağırlık sıralama ağırlıklarıyla ayarlanır).
"""
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from . import evalkit
from .errors import KiteError
from .receptor import AD_ELEMENT

# ---------------- küresel gerilim ----------------
STRAIN_CACHE = evalkit.CACHE / "strain"
N_CONF = 20                 # Wallace 2025 s. 15 adım 2 ("Generate 20 conformers")
ETKDG_SEED = 20261009       # plan sabiti
# Adım sınırı Wallace 2025 s. 16: "Minimisation is killed if the number of steps exceeds 250" (poz ve konformer
# küçültmelerinin ikisi için; kontrolcü kararı, düzeltme turu 1: birincil kaynak plan değerinin, 50 ve 500, üstündedir).
# SOURCE_GAP: kaynakta adım ASE BFGS adımıdır; burada (brief gereği scipy L-BFGS-B) bir L-BFGS-B yinelemesine
# (`maxiter`) eşlenir. Aynı kaynaktaki ikinci durdurma koşulu (herhangi bir adımda max kuvvet > 250 eV/Å) uygulanmaz.
POSE_MAX_STEPS = 250
CONF_MAX_STEPS = 250
# SOURCE_GAP: eV -> kcal/mol dönüşümü kaynak makalelerde yok; fiziksel sabit (CODATA 2018: 1 eV = 96,485332123310018
# kJ/mol; termokimyasal kalori 4,184 J). AIMNet2 enerjisi eV birimindedir (Anstine 2025 s. 10239 "units based on eV,
# Å"; aimnet 0.2.0 ASE arayüzü enerjiyi dönüştürmeden eV olarak verir).
EV_TO_KCAL = 96.485332123310018 / 4.184
# Yakınsama ölçütü: atom başına kuvvet normunun en büyüğü (Wallace 2025 s. 16): "loose convergence criteria
# (max(forces) < 0.50 eV/Å)" poz için, "default BFGS convergence criteria of max(forces) < 0.05 eV/Å" konformerler
# (ve pozun sıkı küçültmesi) için; burada kcal/mol/Å. Wallace aynı ölçütleri MMFF94 ile de kullanır (s. 16, RDKit
# MMFF94 için ASE sarmalayıcısı), bu yüzden MMFF için ayrı eşleme gerekmez (yalnız EV_TO_KCAL birim dönüşümü).
# Sınır adımda ölçüt sağlanmazsa yakınsamama (NotConverged, kod E_STRAIN; son geometri ve enerji istisnada taşınır).
# Wallace s. 16'daki "max kuvvet > 250 eV/Å ise kes" koşulu kontrolcü kararıyla uygulanmaz (sonlu olmayan değer ve
# küçültme hatası bozuk geometrileri zaten yakalar).
POSE_FMAX = 0.50 * EV_TO_KCAL
CONF_FMAX = 0.05 * EV_TO_KCAL
MODELS = ("mmff", "aimnet2")

# AIMNet2 ağırlıkları: aimnet 0.2.0 calculators/model_registry.yaml, "aimnet2" takma adı = aimnet2-wb97m-d3_0,
# URL https://storage.googleapis.com/aimnetcentral/aimnet2v2/AIMNet2/aimnet2_wb97m_d3_0.pt; 05.10.2026'da kuyruk işi
# 014_g5_weights ile bir kez indirildi. Puanlama sırasında indirme yapılmaz.
AIMNET_MODEL_KEY = "aimnet2-wb97m-d3_0"
AIMNET_WEIGHTS = evalkit.CACHE / "aimnet2" / "aimnet2_wb97m_d3_0.pt"
AIMNET_SHA256 = "f0f7c054539ad3261bd36f9b11c56d12f87cb723e25bea7521755bbd3ec24e28"
_AIMNET = {}
AIMNET_VERSION = "0.2.0"


class NotConverged(KiteError):
    """Küçültme sınır adımda yakınsama ölçütünü sağlamadı (kod E_STRAIN). Son geometri (`xyz`), sonlu enerjisi
    (`energy`, kcal/mol) ve kuvvet normu (`fmax`) taşınır."""

    def __init__(self, msg, xyz=None, energy=None, fmax=None):
        super().__init__("E_STRAIN", msg)
        self.xyz, self.energy, self.fmax = xyz, energy, fmax


def total_charge(mol):
    """AIMNet2 toplam yükü: RDKit formal yüklerinin toplamı (plan; Anstine 2025 s. 10229 Şekil 1: Q model girdisi)."""
    return int(sum(a.GetFormalCharge() for a in mol.GetAtoms()))


def _aimnet_calculator():
    """Ağırlık dosyası SHA256 ile doğrulanır; dosya yoksa ya da uyuşmazsa E_AIMNET_WEIGHTS (indirme yok)."""
    path = Path(AIMNET_WEIGHTS)
    key = str(path)
    if key in _AIMNET:
        return _AIMNET[key]
    if not path.is_file():
        raise KiteError("E_AIMNET_WEIGHTS", f"{path} yok (ağırlıklar puanlamada indirilmez)")
    got = evalkit.sha256(path)
    if got != AIMNET_SHA256:
        raise KiteError("E_AIMNET_WEIGHTS", f"{path} SHA256 {got} != {AIMNET_SHA256}")
    import torch
    torch.set_num_threads(1)
    _aimnet020_disable_compile()
    from aimnet.calculators import AIMNet2Calculator
    calc = AIMNet2Calculator(str(path), device="cpu")
    _aimnet020_nblists(calc)      # API denetimi yükleme anında
    _AIMNET[key] = calc
    return calc


# ---- aimnet 0.2.0 geçici çözümleri (tek yerde; sürüm değişirse yüksek sesle düşer) ----
def _aimnet020_check():
    import aimnet
    v = getattr(aimnet, "__version__", None)
    if v != AIMNET_VERSION:
        raise KiteError("E_AIMNET_API", f"aimnet {v!r}: geçici çözümler {AIMNET_VERSION} için yazıldı, yeniden doğrula")


def _aimnet020_disable_compile():
    """aimnet 0.2.0 komşu listesi (nvalchemiops `prepare_batch_idx_ptr`) torch.compile ister; WSL'de C++ derleyici
    yok (`InvalidCxxCompiler`, kuyruk işi 015). Derleme süreç genelinde kapatılır, aynı işlem sırayla (eager) yürür
    (iş 016). KITE'de torch başka yerde kullanılmaz."""
    _aimnet020_check()
    import torch._dynamo
    torch._dynamo.config.disable = True


def _aimnet020_nblists(calc):
    """aimnet 0.2.0 `AIMNet2Calculator._nblist` (özel öznitelik, `AdaptiveNeighborList`) komşu tamponunu
    (`max_neighbors`) önceki çağrıya göre küçültür. Küçük moleküllerden sonra (etanol, bütan: tampon 16) asetaminofen
    konformerlerinin 10/20'si L-BFGS-B'de enerji azalmadan durdu (iş 021); yeni hesaplayıcıyla (020) ve tampon atom
    sayısına sabitlenince (022) 20/20 yakınsadı. Dönüş: tamponu sabitlenecek liste (`_nblist` ve varsa `_nblist_lr`).
    Öznitelik ya da sınıf yoksa KiteError("E_AIMNET_API")."""
    _aimnet020_check()
    try:
        from aimnet.calculators.calculator import AdaptiveNeighborList
    except ImportError as e:
        raise KiteError("E_AIMNET_API", f"AdaptiveNeighborList yok: {e}") from None
    out = []
    for name in ("_nblist", "_nblist_lr"):
        nl = getattr(calc, name, None)
        if nl is None and name == "_nblist_lr":
            continue
        if not isinstance(nl, AdaptiveNeighborList) or not hasattr(nl, "max_neighbors"):
            raise KiteError("E_AIMNET_API", f"AIMNet2Calculator.{name}.max_neighbors bulunamadı")
        out.append(nl)
    return out


def _aimnet020_pin(nblists, n_atoms):
    """Komşu tamponunu atom sayısına (16'nın katı) sabitler: komşu sayısı N - 1'i aşamaz, kesilme olmaz."""
    cap = max(16, 16 * ((int(n_atoms) + 15) // 16))
    for nl in nblists:
        nl.max_neighbors = cap


class EnergyModel:
    """Ligand iç enerjisi (kcal/mol) ve gradyanı. name: "mmff" | "aimnet2"."""

    def __init__(self, name):
        if name not in MODELS:
            raise ValueError(f"enerji modeli {name!r}: beklenen {MODELS}")
        self.name = name

    @property
    def ident(self):
        """Önbellek anahtarına giren model kimliği."""
        if self.name == "mmff":
            from rdkit import __version__ as rdv
            return f"mmff94-rdkit-{rdv}"
        return f"aimnet2:{AIMNET_MODEL_KEY}:{AIMNET_SHA256}"

    def _fg(self, mol):
        """x (düz, Å) -> (E kcal/mol, gradyan kcal/mol/Å düz)."""
        if self.name == "mmff":
            # SOURCE_GAP: MMFF94 parametreleri (Halgren 1996 bölüm II ila V) klasörde yok; RDKit uygulaması, varsayılan
            # ayarlar (MMFF94, sabit dielektrik 1, bağsız etkileşim eşiği RDKit varsayılanı).
            m = Chem.Mol(mol)
            props = AllChem.MMFFGetMoleculeProperties(m)
            if props is None or not AllChem.MMFFHasAllMoleculeParams(m):
                raise KiteError("E_STRAIN", "MMFF94 parametreleri eksik")
            ff = AllChem.MMFFGetMoleculeForceField(m, props)
            if ff is None:
                raise KiteError("E_STRAIN", "MMFF94 kuvvet alanı kurulamadı")

            def fg(x):
                p = list(map(float, x))
                return float(ff.CalcEnergy(p)), np.asarray(ff.CalcGrad(p), dtype=np.float64)
            return fg

        import torch
        calc = _aimnet_calculator()
        numbers = torch.tensor([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=torch.int64)
        charge = torch.tensor(float(total_charge(mol)))

        nblists = _aimnet020_nblists(calc)
        n_atoms = mol.GetNumAtoms()

        def fg(x):
            _aimnet020_pin(nblists, n_atoms)
            coord = torch.tensor(np.asarray(x, dtype=np.float64).reshape(-1, 3), dtype=torch.float32, requires_grad=True)
            try:
                out = calc.eval({"coord": coord, "numbers": numbers, "charge": charge})
            except ValueError as e:     # desteklenmeyen element (Anstine 2025 s. 10238: 14 element)
                raise KiteError("E_STRAIN", f"AIMNet2: {e}") from None
            e = out["energy"].sum()
            g = torch.autograd.grad(e, coord)[0]
            return float(e.item()) * EV_TO_KCAL, g.detach().double().numpy().reshape(-1) * EV_TO_KCAL
        return fg

    def energy(self, mol, xyz):
        e, _ = self._fg(mol)(np.asarray(xyz, dtype=np.float64).reshape(-1))
        return e

    def relax(self, mol, xyz, max_steps, fmax=CONF_FMAX):
        """L-BFGS-B ile en çok max_steps yineleme; atom başına en büyük kuvvet normu <= fmax olmalı. Ölçüt
        sağlanmazsa NotConverged (E_STRAIN; son geometri ve enerjiyle); sonlu olmayan değer ya da küçültücü hatası
        KiteError E_STRAIN. Dönüş (xyz, E kcal/mol)."""
        fg = self._fg(mol)
        x0 = np.asarray(xyz, dtype=np.float64).reshape(-1)
        try:
            # gtol bileşen başına: |g_k| <= fmax/sqrt(3) atom normu <= fmax için yeterli; ftol=0 erken durmayı kapatır.
            res = minimize(fg, x0, jac=True, method="L-BFGS-B",
                           options=dict(maxiter=int(max_steps), gtol=fmax / math.sqrt(3.0), ftol=0.0))
        except KiteError:
            raise
        except Exception as e:
            raise KiteError("E_STRAIN", f"küçültme hatası: {e!r}") from None
        e, g = fg(res.x)
        f_max = float(np.max(np.linalg.norm(g.reshape(-1, 3), axis=1)))
        if not (math.isfinite(e) and math.isfinite(f_max)):
            raise KiteError("E_STRAIN", f"sonlu olmayan enerji ya da gradyan ({self.name})")
        if f_max > fmax:
            raise NotConverged(f"yakınsamadı ({self.name}): {max_steps} adımda fmax {f_max:.3f} > {fmax:.3f} "
                               f"kcal/mol/Å ({res.message})", xyz=res.x.reshape(-1, 3), energy=float(e), fmax=f_max)
        return res.x.reshape(-1, 3), float(e)


_MODEL_CACHE = {}


def _model(model):
    if isinstance(model, EnergyModel):
        return model
    if model not in _MODEL_CACHE:
        _MODEL_CACHE[model] = EnergyModel(model)
    return _MODEL_CACHE[model]


def reference_energy(lig, model, n_conf=N_CONF, seed=ETKDG_SEED, cache_dir=STRAIN_CACHE):
    """min E(bütün gevşetilmiş serbest konformerlerin son enerjileri) (kcal/mol). Konformerler ligandın kendi grafından
    (query.sdf, açık H'ler, stereo 3B'den) RDKit ETKDGv3 ile (RMSD budaması yok), her biri CONF_MAX_STEPS adım ve
    CONF_FMAX ölçütüyle. Kontrolcü kararı (düzeltme turu 2, iki modelde aynı): yakınsamayan konformerin (NotConverged)
    son enerjisi de minimuma girer; sayısı ve kimlikleri önbellekte tanı olarak tutulur. Sonlu olmayan enerji ve
    diğer hatalar (küçültme hatası, MMFF parametresi yok, AIMNet2'nin desteklemediği element) E_STRAIN olarak düşer.
    Önbellek: <cache_dir>/<ligand SHA>_<model>.json; ligand SHA, ligand mol bloğunun SHA256'sının ilk 16 karakteri;
    parametreler (model kimliği dahil) dosyadakiyle aynı değilse yeniden hesaplanır."""
    em = _model(model)
    block = Chem.MolToMolBlock(lig.mol)
    lig_sha = hashlib.sha256(block.encode("utf-8")).hexdigest()[:16]
    params = dict(model=em.ident, n_conf=int(n_conf), seed=int(seed), embed="ETKDGv3", max_steps=CONF_MAX_STEPS,
                  fmax=CONF_FMAX, nonconverged="included", ligand_sha256=hashlib.sha256(block.encode("utf-8")).hexdigest())
    path = Path(cache_dir) / f"{lig_sha}_{em.name}.json"
    if path.is_file():
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("params") == params:
            return float(d["e_ref"])
    t0 = time.perf_counter()
    m = Chem.Mol(lig.mol)
    Chem.AssignStereochemistryFrom3D(m)
    p = AllChem.ETKDGv3()
    p.randomSeed = int(seed)
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=int(n_conf), params=p))
    if not cids:
        raise KiteError("E_STRAIN", "ETKDG konformer gömme başarısız")
    energies, nonconv = {}, {}
    for c in cids:
        try:
            energies[int(c)] = em.relax(lig.mol, m.GetConformer(c).GetPositions(), CONF_MAX_STEPS, fmax=CONF_FMAX)[1]
        except NotConverged as e:
            if e.energy is None or not math.isfinite(e.energy):
                raise KiteError("E_STRAIN", f"yakınsamayan konformer {c} sonlu enerji taşımıyor") from None
            energies[int(c)] = float(e.energy)
            nonconv[int(c)] = str(e)
    e_ref = float(min(energies.values()))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(params=params, e_ref=e_ref, energies={str(k): v for k, v in energies.items()},
                                   n_embedded=len(cids), n_converged=len(cids) - len(nonconv),
                                   n_nonconverged=len(nonconv), nonconverged={str(k): v for k, v in nonconv.items()},
                                   time_s=time.perf_counter() - t0), indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return e_ref


def strain(lig, xyz, model, cache_dir=STRAIN_CACHE):
    """Küresel gerilim (kcal/mol): poz POSE_MAX_STEPS adım ve POSE_FMAX ölçütüyle gevşetilir;
    E(gevşetilmiş poz) - min(reference_energy, E(gevşetilmiş poz)) >= 0."""
    em = _model(model)
    e_ref = reference_energy(lig, em, cache_dir=cache_dir)
    _, e_pose = em.relax(lig.mol, xyz, POSE_MAX_STEPS, fmax=POSE_FMAX)
    return float(e_pose - min(e_ref, e_pose))


# ---------------- AutoDock4 desolvasyonu ----------------
_D = json.loads((Path(__file__).resolve().parent / "data" / "ad4_desolv_huey2007.json").read_text(encoding="utf-8"))
ASP = {k: float(v["asp"]) for k, v in _D["ASP"]["values"].items()}      # Tablo 1, s. 1147
QASP = float(_D["QASP"]["value"])                                         # Tablo 1 dipnotu, s. 1147
SIGMA = float(_D["sigma_A"]["value"])                                     # s. 1147
RADIUS = {k: float(v) for k, v in _D["contact_radius_A"]["values"].items()}   # s. 1147; hacim = temas yarıçaplı küre
ASP_OTHER = sum(ASP.values()) / len(ASP)                                  # s. 1147: diğer tipler altı tipin ortalaması
# SOURCE_GAP (plan): AD tipi -> Tablo 1 tipi eşlemesi. H'nin ve diğer tiplerin yarıçapı kaynakta yok: hacim (V)
# tarafında katkı vermezler, S tarafında verirler. Bu sözlük dışındaki tanınmış AD tipleri (F, Cl, P, metaller,
# NS, OS, HS, H, O ...) ortalama ASP alır; element olarak tanınmayan tip E_AD_TYPE.
AD_DESOLV_TYPE = {"C": "C", "A": "A", "N": "N", "NA": "N", "OA": "O", "HD": "H", "S": "S", "SA": "S"}
# SOURCE_GAP: Huey 2007 desolvasyon toplamı için uzaklık kesimi vermez. R_CUT'ta Gauss çarpanı
# exp(-25² / (2 · 3,5²)) ≈ 8e-12; kesim dışı katkı gerçek vakada 1e-6'nın altında (test_desolv_cutoff_effect).
R_CUT = 25.0
_PT = Chem.GetPeriodicTable()
_ELEMENTS = frozenset(_PT.GetElementSymbol(z) for z in range(1, 119))


def _ad_params(ad):
    if ad in AD_DESOLV_TYPE:
        t = AD_DESOLV_TYPE[ad]
        r = RADIUS.get(t)
        return ASP[t], (0.0 if r is None else 4.0 / 3.0 * math.pi * r ** 3)
    if AD_ELEMENT.get(ad, ad) not in _ELEMENTS:
        raise KiteError("E_AD_TYPE", f"AD tipi {ad!r} tanınmıyor")
    return ASP_OTHER, 0.0


def _read_pdbqt(path):
    """PDBQT atomlarının AD tipleri, kısmi yükleri (sütun 71 ila 76) ve koordinatları. Yük sütunu eksik ya da sayı
    değilse E_PDBQT_CHARGE (sıfır sayılmaz)."""
    types, q, xyz = [], [], []
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        if not l.startswith(("ATOM", "HETATM")):
            continue
        try:
            q.append(float(l[70:76]))
        except ValueError:
            raise KiteError("E_PDBQT_CHARGE", f"{path}: kısmi yük yok: {l.rstrip()!r}") from None
        t = l[77:79].strip()
        if not t:
            raise KiteError("E_AD_TYPE", f"{path}: AD tipi yok: {l.rstrip()!r}")
        types.append(t)
        xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    if not types:
        raise ValueError(f"{path}: atom yok")
    return types, np.array(q, dtype=np.float64), np.array(xyz, dtype=np.float64).reshape(-1, 3)


def _sv(types, q):
    p = [_ad_params(t) for t in types]
    asp = np.array([a for a, _ in p], dtype=np.float64)
    vol = np.array([v for _, v in p], dtype=np.float64)
    return asp + QASP * np.abs(q), vol       # denklem 4: S_i = ASP_i + QASP |q_i|


class Desolvation:
    """AutoDock4 desolvasyonu, ligand-protein çiftleri üzerinden (Huey 2007 denklem 2, W_sol olmadan):
    Σ_{i∈L} Σ_{j∈P} (S_i V_j + S_j V_i) exp(-r_ij² / (2σ²)), r_ij <= R_CUT.

    rec: reseptör PDBQT yolu; lig: ligand PDBQT yolu (AD tipleri ve kısmi yükler hazırlanmış dosyalardan; ligand
    birleşik atom modelinde ağır atomlar ve polar H'ler, s. 1147). order: ligand PDBQT atomu n'nin KITE ligand atom
    indeksi (Ligand.pdbqt_order); None ise xyz PDBQT sırasındadır.

    receptor_charges_absent: reseptör PDBQT'sindeki bütün kısmi yükler 0 ise True (hazırlanmış R04-PB1 reseptörlerinin
    hepsi böyle: 408 dosya, 2 062 066 atom, kuyruk işi 015); o zaman reseptör tarafında S_j = ASP_j. Bazı yükler sıfır
    değilse yükler olduğu gibi kullanılır. Ligand tarafı her zaman S_i = ASP_i + QASP |q_i|."""

    def __init__(self, rec, lig, order=None):
        lt, lq, _ = _read_pdbqt(lig)
        rt, rq, rxyz = _read_pdbqt(rec)
        self.lig_S, self.lig_V = _sv(lt, lq)
        # SOURCE_GAP (kontrolcü kararı, düzeltme turu 1): hazırlanmış reseptör PDBQT'leri kısmi yük taşımaz (hazırlıkta
        # hepsi 0,000 yazılmış). Huey 2007 denklem 4 (s. 1147) reseptör atomları için de S_j = ASP_j + QASP |q_j| ister;
        # yük yokken QASP |q_j| terimi açıkça düşürülür ve `receptor_charges_absent` ile kayda geçer (sıfır yük
        # sessizce gerçek yük sayılmaz). Sonuçta reseptörün yüklü ve polar atomlarının desolvasyon cezası eksik kalır.
        self.receptor_charges_absent = bool(np.all(rq == 0.0))
        if self.receptor_charges_absent:
            self.rec_S, self.rec_V = _sv(rt, np.zeros_like(rq))      # S_j = ASP_j
        else:
            self.rec_S, self.rec_V = _sv(rt, rq)
        self.rec_xyz = rxyz
        self.order = np.arange(len(lt), dtype=np.int64) if order is None else np.asarray(order, dtype=np.int64)
        if self.order.shape != (len(lt),):
            raise ValueError(f"order uzunluğu {len(self.order)} != ligand PDBQT atom sayısı {len(lt)}")
        self._tree = cKDTree(rxyz)

    @classmethod
    def from_case(cls, case, lig):
        return cls(case["receptor"], case["query_pdbqt"], order=lig.pdbqt_order)

    def value(self, xyz):
        x = np.asarray(xyz, dtype=np.float64)[self.order]
        pairs = cKDTree(x).sparse_distance_matrix(self._tree, R_CUT, output_type="ndarray")
        i, j, r = pairs["i"], pairs["j"], pairs["v"]
        w = np.exp(-(r * r) / (2.0 * SIGMA * SIGMA))
        return float(np.sum((self.lig_S[i] * self.rec_V[j] + self.rec_S[j] * self.lig_V[i]) * w))


# ---------------- toplu hesap ----------------
class Context:
    """compute() bağlamı: ligand (gerilim için) ve Desolvation (desolv için)."""

    def __init__(self, lig, desolv=None, cache_dir=STRAIN_CACHE):
        self.lig, self.desolv, self.cache_dir = lig, desolv, cache_dir

    @classmethod
    def from_case(cls, case, lig, cache_dir=STRAIN_CACHE):
        return cls(lig, Desolvation.from_case(case, lig), cache_dir)


def compute(names, ctx, xyz):
    """İstenen ek terimler -> {ad: değer}. Adlar ScoreConfig.EXTRA_TERMS içinden; "elec" Görev 5b'ye kadar
    NotImplementedError, bilinmeyen ad ValueError."""
    out = {}
    for n in names:
        if n == "strain_mmff":
            out[n] = strain(ctx.lig, xyz, "mmff", cache_dir=ctx.cache_dir)
        elif n == "strain_aimnet2":
            out[n] = strain(ctx.lig, xyz, "aimnet2", cache_dir=ctx.cache_dir)
        elif n == "desolv":
            if ctx.desolv is None:
                raise ValueError("bağlamda Desolvation yok")
            out[n] = ctx.desolv.value(xyz)
        elif n == "elec":
            raise NotImplementedError("elec terimi henüz uygulanmadı (Görev 5b)")
        else:
            raise ValueError(f"ek terim {n!r} bilinmiyor")
    return out
