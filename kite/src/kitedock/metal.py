"""Metal koordinasyon geometrisi (Korb 2009, denklem 14 ve 15 metni).

Mg ve Ca denklem 14 (metal-akseptör mesafesi ve açısı) ile skorlanır. Diğer metallerde koordine eden protein
atomlarına Kabsch ile tetrahedron veya oktahedron uydurulur (küçük sapmalı olan seçilir); boş köşelerde
metalden 2,2 Å uzakta uydurma noktaları tanımlanır (denklem 15).
"""
from itertools import permutations

import numpy as np

EQ14_ELEMENTS = frozenset({"Mg", "Ca"})          # Korb 2009 metni
POINT_DIST = 2.2                                 # Korb 2009 metni: boş köşeler metalden 2,2 Å
# SOURCE_GAP: koordine eden atom tanımı kaynakta yok. Metalden 2,8 Å içindeki N/O/S (kofaktör HETATM dahil).
COORD_CUTOFF = 2.8
TETRA = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64) / np.sqrt(3.0)
OCTA = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)


def coordinating(rec, m):
    d = np.linalg.norm(rec.xyz - rec.xyz[m], axis=1)
    return np.array([i for i in np.where(d <= COORD_CUTOFF)[0]
                     if i != m and rec.elem[i] in ("N", "O", "S")], dtype=np.int64)


def _fit(dirs, verts):
    """Köşe atamaları üzerinde dönme-yalnız Kabsch; (rmsd, R, kullanılan köşeler)."""
    best = (np.inf, None, None)
    for perm in permutations(range(len(verts)), len(dirs)):
        v = verts[list(perm)]
        u, _, vt = np.linalg.svd(v.T @ dirs)
        r = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        rmsd = float(np.sqrt(np.mean(np.sum((v @ r.T - dirs) ** 2, axis=1))))
        if rmsd < best[0] - 1e-12:
            best = (rmsd, r, set(perm))
    return best


def analyze(rec, m):
    """('eq14', []) veya ('poly', [boş köşe noktaları])."""
    if rec.elem[m] in EQ14_ELEMENTS:
        return "eq14", []
    coord = coordinating(rec, m)
    k = len(coord)
    if k < 2:
        return "eq14", []  # SOURCE_GAP: polihedron kurulamaz, denklem 14'e dönülür
    dirs = rec.xyz[coord] - rec.xyz[m]
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    fits = []
    if k <= 4:
        fits.append((*_fit(dirs, TETRA), TETRA))
    if k <= 6:
        fits.append((*_fit(dirs, OCTA), OCTA))
    if not fits:
        return "poly", []  # SOURCE_GAP: 6'dan fazla koordine eden atom; boş köşe yok, yalnız PLP
    rmsd, r, used, verts = min(fits, key=lambda f: f[0])  # eşitlikte tetrahedron (önce listelenir)
    free = [j for j in range(len(verts)) if j not in used]
    return "poly", [rec.xyz[m] + POINT_DIST * (r @ verts[j]) for j in free]


def mode(rec, m):
    return analyze(rec, int(m))[0]


def coord_points(rec):
    out = []
    for m in rec.metals:
        md, pts = analyze(rec, int(m))
        if md == "poly":
            out.extend((int(m), p) for p in pts)
    return out
