"""Ligand modeli: torsiyon ağacı, poz kurma ve poz uydurma.

Poz parametreleri: dönme vektörü (rotvec, radyan), öteleme (Å) ve her dönebilen bağ için xyz0'a göre
torsiyon farkı (radyan). Torsiyonlar ebeveynden çocuğa sırayla, o anki bağ ekseni etrafında, bağın çocuk
tarafındaki tüm atomları (apolar H'ler dahil) döndürerek uygulanır; ardından kök parçanın ağır atom
merkezi etrafında katı dönme ve öteleme gelir. Sıfır parametreler xyz0'ı verir.
"""
from collections import deque
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

ETKDG_SEED = 20260926
ROT_SMARTS = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")
_OFF_AXIS_A = 0.05  # referans atomun bağ eksenine en küçük uzaklığı (Å); sayısal güvenlik eşiği


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def _dihedral(p0, p1, p2, p3):
    """i-j-k-l dihedrali (radyan). k tarafındaki atomun j->k ekseni etrafında sağ el kuralıyla
    +θ dönmesi dihedrali +θ değiştirir."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
    w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1, v) * w, axis=-1)
    return np.arctan2(y, x)


def _rotate_about(points, origin, axis, angle):
    """Rodrigues: noktaları origin'den geçen birim eksen etrafında angle kadar döndürür."""
    u = axis / np.linalg.norm(axis)
    v = points - origin
    c, s = np.cos(angle), np.sin(angle)
    return origin + v * c + np.cross(u, v) * s + np.outer(v @ u, u) * (1.0 - c)


def _kabsch(p, q):
    """q ≈ p @ R.T + t olacak şekilde en küçük kareler dönmesi R ve ötelemesi t (yansıma yok)."""
    mp, mq = p.mean(axis=0), q.mean(axis=0)
    h = (p - mp).T @ (q - mq)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, mq - mp @ r.T


class Ligand:
    def __init__(self, mol, rot_bonds, root_seed=None, pdbqt_order=None):
        if mol.GetNumConformers() != 1:
            raise ValueError("Ligand tam olarak bir konformer içermeli")
        for a in mol.GetAtoms():
            n_h_atoms = sum(nb.GetAtomicNum() == 1 for nb in a.GetNeighbors())
            # includeNeighbors=True: örtük + açık sayılı + komşu H atomları; yalnız komşu H atomlarına eşit olmalı.
            if a.GetTotalNumHs(includeNeighbors=True) != n_h_atoms:
                raise ValueError("Tüm hidrojenler açık atom olmalı (query.sdf H'leri içermeli)")
        self.mol = mol
        self.xyz0 = np.array(mol.GetConformer().GetPositions(), dtype=np.float64)
        n = mol.GetNumAtoms()
        self.heavy = np.array([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1], dtype=np.int64)
        is_heavy = np.zeros(n, dtype=bool)
        is_heavy[self.heavy] = True
        adj = [[nb.GetIdx() for nb in a.GetNeighbors()] for a in mol.GetAtoms()]
        self.rot_bonds = [(int(j), int(k)) for j, k in rot_bonds]

        self.moving = []
        for j, k in self.rot_bonds:
            if mol.GetBondBetweenAtoms(j, k) is None:
                raise ValueError(f"Dönebilen bağ ({j},{k}) molekülde yok")
            seen, queue = {k}, deque([k])
            while queue:
                a = queue.popleft()
                for b in adj[a]:
                    if a == k and b == j:
                        continue
                    if b == j:
                        raise ValueError(f"Dönebilen bağ ({j},{k}) halka içinde")
                    if b not in seen:
                        seen.add(b)
                        queue.append(b)
            self.moving.append(np.array(sorted(seen), dtype=np.int64))
        sets = [set(m.tolist()) for m in self.moving]
        for x in range(len(sets)):
            for y in range(x + 1, len(sets)):
                if sets[x] & sets[y] and not (sets[x] <= sets[y] or sets[y] <= sets[x]):
                    raise ValueError("Torsiyon ağacı iç içe değil")
        in_moving = set().union(*sets) if sets else set()
        self.root = np.array(sorted(set(range(n)) - in_moving), dtype=np.int64)
        if len(self.root) == 0:
            raise ValueError("Kök parça boş")
        if root_seed is not None and not set(int(a) for a in root_seed) <= set(self.root.tolist()):
            raise ValueError("PDBQT kök tanımı torsiyon ağacıyla uyuşmuyor")
        root_heavy = self.root[is_heavy[self.root]]
        self.center = self.xyz0[root_heavy if len(root_heavy) else self.root].mean(axis=0)
        # Ebeveyn önce: ata bağın hareketli kümesi torununkini kesin olarak kapsar.
        self._order = sorted(range(len(self.rot_bonds)), key=lambda t: -len(self.moving[t]))

        refs, heavy_def = [], []
        for t, (j, k) in enumerate(self.rot_bonds):
            mov = sets[t]
            i = self._pick_ref(j, k, [b for b in adj[j] if b != k], [a for a in self.heavy if a not in mov and a not in (j, k)], is_heavy)
            l = self._pick_ref(k, j, [b for b in adj[k] if b != j], [a for a in self.heavy if a in mov and a != k], is_heavy)
            heavy_def.append(i is not None and l is not None and bool(is_heavy[j] and is_heavy[k]))
            if i is None:
                i = next((b for b in adj[j] if b != k), None)
                if i is None:
                    i = next((a for a in range(n) if a not in mov and a not in (j, k)), None)
            if l is None:
                l = next(b for b in adj[k] if b != j) if len(adj[k]) > 1 else None
            if i is None or l is None:
                raise ValueError(f"Dönebilen bağ ({j},{k}) için dihedral referans atomu yok")
            refs.append((i, j, k, l))
        self.tors_ref = np.array(refs, dtype=np.int64).reshape(-1, 4)
        # False: bağın çocuk tarafında eksen dışı ağır atom yok (terminal OH/NH gibi polar H dönmeleri).
        self.tors_heavy = np.array(heavy_def, dtype=bool)
        self.pdbqt_order = None if pdbqt_order is None else np.asarray(pdbqt_order, dtype=np.int64)

    def _pick_ref(self, a, b, neighbors, fallback, is_heavy):
        """a-b ekseni için a tarafında eksen dışı ağır referans atom; önce a'nın ağır komşuları, sonra en yakın ağır atom."""
        axis = self.xyz0[b] - self.xyz0[a]
        axis = axis / np.linalg.norm(axis)

        def off_axis(x):
            v = self.xyz0[x] - self.xyz0[a]
            return np.linalg.norm(v - (v @ axis) * axis) > _OFF_AXIS_A

        for x in sorted(nb for nb in neighbors if is_heavy[nb]):
            if off_axis(x):
                return int(x)
        for x in sorted(fallback, key=lambda x: (np.linalg.norm(self.xyz0[x] - self.xyz0[a]), x)):
            if off_axis(x):
                return int(x)
        return None

    # ---------------- kurucular ----------------
    @classmethod
    def from_files(cls, sdf, pdbqt):
        with Path(sdf).open("rb") as f:
            records = list(Chem.ForwardSDMolSupplier(f, removeHs=False))
        if len(records) != 1 or records[0] is None:
            raise ValueError("query.sdf tam olarak bir geçerli molekül içermeli")
        mol = records[0]
        lines = Path(pdbqt).read_text(encoding="utf-8").splitlines()
        serial_to_sdf = {}
        for l in lines:
            if l.startswith("REMARK INDEX MAP"):
                v = list(map(int, l.split()[3:]))
                for a, s in zip(v[::2], v[1::2]):
                    serial_to_sdf[s] = a - 1
        atoms = [l for l in lines if l.startswith(("ATOM", "HETATM"))]
        try:
            order = [serial_to_sdf[int(l[6:11])] for l in atoms]
        except KeyError as e:
            raise ValueError(f"PDBQT atomu INDEX MAP içinde yok: {e}") from None
        xyz0 = mol.GetConformer().GetPositions()
        for l, idx in zip(atoms, order):
            is_h = mol.GetAtomWithIdx(idx).GetAtomicNum() == 1
            if is_h != l[77:79].strip().startswith("H"):
                raise ValueError(f"PDBQT atom tipi SDF elementiyle uyuşmuyor: {l[12:16].strip()}")
            if np.max(np.abs(np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]) - xyz0[idx])) > 2e-3:
                raise ValueError("PDBQT ve SDF koordinatları uyuşmuyor")
        heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
        if not heavy <= set(order):
            raise ValueError("PDBQT tüm ağır atomları içermiyor")
        rot, root_seed, in_root = [], [], False
        for l in lines:
            if l.startswith("ROOT"):
                in_root = True
            elif l.startswith("ENDROOT"):
                in_root = False
            elif in_root and l.startswith(("ATOM", "HETATM")):
                root_seed.append(serial_to_sdf[int(l[6:11])])
            elif l.startswith("BRANCH"):
                a, b = map(int, l.split()[1:3])
                rot.append((serial_to_sdf[a], serial_to_sdf[b]))
        return cls(mol, rot, root_seed=root_seed, pdbqt_order=order)

    @classmethod
    def from_mol(cls, mol, rot_bonds=None):
        """Sentetik testler için: konformer yoksa H eklenir ve ETKDG (tohum 20260926) ile gömülür.
        rot_bonds verilmezse ağır atom derecesine göre SMARTS ile bulunur (terminal X-H dahil değil);
        kök, en çok ağır atom içeren katı parçadır."""
        mol = Chem.Mol(mol)
        if mol.GetNumConformers() == 0:
            mol = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = ETKDG_SEED
            if AllChem.EmbedMolecule(mol, params) != 0:
                raise ValueError("ETKDG gömme başarısız")
        else:
            mol = Chem.AddHs(mol, addCoords=True)
        if rot_bonds is None:
            heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
            hmol = Chem.RemoveHs(mol)
            pairs = {tuple(sorted((heavy[a], heavy[b]))) for a, b in hmol.GetSubstructMatches(ROT_SMARTS)}
            rot_bonds = sorted(pairs)
        return cls(mol, _orient(mol, rot_bonds))

    # ---------------- poz ----------------
    def _apply_torsions(self, x, tors):
        for t in self._order:
            d = tors[t]
            if d != 0.0:
                j, k = self.rot_bonds[t]
                m = self.moving[t]
                x[m] = _rotate_about(x[m], x[k], x[k] - x[j], d)
        return x

    def build(self, rotvec, trans, tors):
        tors = np.asarray(tors, dtype=np.float64)
        if tors.shape != (len(self.rot_bonds),):
            raise ValueError("Torsiyon sayısı dönebilen bağ sayısıyla uyuşmuyor")
        x = self._apply_torsions(self.xyz0.copy(), tors)
        r = Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64)).as_matrix()
        return (x - self.center) @ r.T + self.center + np.asarray(trans, dtype=np.float64)

    def dihedrals(self, xyz):
        x = np.asarray(xyz, dtype=np.float64)
        if len(self.tors_ref) == 0:
            return np.zeros(0)
        r = self.tors_ref
        return _dihedral(x[r[:, 0]], x[r[:, 1]], x[r[:, 2]], x[r[:, 3]])

    def fit(self, target_heavy):
        """Ağır atom hedefine (H, 3; self.heavy sırasında) uydurma: torsiyonlar ebeveynden çocuğa hedef
        dihedrallerden kurulur, sonra ağır atomlarda Kabsch. Ağır atomla tanımlanamayan torsiyonlar
        (tors_heavy False) xyz0 değerinde kalır. Dönüş: (rotvec, trans, tors, rmsd)."""
        target = np.asarray(target_heavy, dtype=np.float64)
        if target.shape != (len(self.heavy), 3):
            raise ValueError("Hedef ağır atom dizisi boyutu uyuşmuyor")
        full = np.full_like(self.xyz0, np.nan)
        full[self.heavy] = target
        x = self.xyz0.copy()
        tors = np.zeros(len(self.rot_bonds))
        for t in self._order:
            if not self.tors_heavy[t]:
                continue
            i, j, k, l = self.tors_ref[t]
            d = float(_wrap(_dihedral(full[i], full[j], full[k], full[l]) - _dihedral(x[i], x[j], x[k], x[l])))
            x[self.moving[t]] = _rotate_about(x[self.moving[t]], x[k], x[k] - x[j], d)
            tors[t] = d
        r, t_ = _kabsch(x[self.heavy], target)
        rotvec = Rotation.from_matrix(r).as_rotvec()
        trans = t_ + self.center @ r.T - self.center
        built = self.build(rotvec, trans, tors)[self.heavy]
        rmsd = float(np.sqrt(np.mean(np.sum((built - target) ** 2, axis=1))))
        return rotvec, trans, tors, rmsd

    def to_pdbqt(self, xyz, template_text):
        """Koordinatları query.pdbqt şablonuna yazar (tek model, aynı atom sırası ve adları)."""
        if self.pdbqt_order is None:
            raise ValueError("Bu ligand PDBQT'den kurulmadı; şablon sırası yok")
        xyz = np.asarray(xyz, dtype=np.float64)
        out, n = [], 0
        for l in template_text.splitlines():
            if l.startswith(("ATOM", "HETATM")):
                if n >= len(self.pdbqt_order):
                    raise ValueError("Şablon atom sayısı uyuşmuyor")
                p = xyz[self.pdbqt_order[n]]
                l = f"{l[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{l[54:]}"
                n += 1
            out.append(l)
        if n != len(self.pdbqt_order):
            raise ValueError("Şablon atom sayısı uyuşmuyor")
        return "\n".join(out) + "\n"


def _orient(mol, rot_bonds):
    """Dönebilen bağları kök parçadan (en çok ağır atomlu katı parça) dışa doğru (ebeveyn, çocuk) yönler."""
    n = mol.GetNumAtoms()
    cut = {frozenset(b) for b in rot_bonds}
    frag = [-1] * n
    nf = 0
    for s in range(n):
        if frag[s] >= 0:
            continue
        frag[s] = nf
        queue = deque([s])
        while queue:
            a = queue.popleft()
            for nb in mol.GetAtomWithIdx(a).GetNeighbors():
                b = nb.GetIdx()
                if frag[b] < 0 and frozenset((a, b)) not in cut:
                    frag[b] = nf
                    queue.append(b)
        nf += 1
    heavy_count = [0] * nf
    for a in mol.GetAtoms():
        if a.GetAtomicNum() > 1:
            heavy_count[frag[a.GetIdx()]] += 1
    root = max(range(nf), key=lambda f: (heavy_count[f], -f))
    seen, queue, oriented = {root}, deque([root]), []
    while queue:
        f = queue.popleft()
        for j, k in rot_bonds:
            for a, b in ((j, k), (k, j)):
                if frag[a] == f and frag[b] not in seen:
                    seen.add(frag[b])
                    queue.append(frag[b])
                    oriented.append((a, b))
    if len(oriented) != len(rot_bonds):
        raise ValueError("Dönebilen bağlar ağaç oluşturmuyor")
    return oriented
