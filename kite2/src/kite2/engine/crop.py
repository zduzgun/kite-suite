"""Kutu merkezli cep kırpma (Plan 2 Görev 4).

Seçim, Boltz `AffinityCropper.crop` döngüsünün kopyasıdır (`boltz/data/crop/affinity.py:58-164`); tek fark
uzaklıktır: ligand koordinatı bilinmediği için ligand belirteçlerine uzaklık yerine belirteç merkezinin kutuya
uzaklığı kullanılır, sorgu ligandının belirteçleri her zaman ilk seçilir.

Kırpma yapı düzeyinde yapılır: seçilen atomlarla yeni, kendi içinde tutarlı bir `StructureV2` kurulur ve kalıntı
kısıtları yeniden indekslenir. Gerekçe: Boltz'un kalıntı kısıtları (`chiral_atom_index` vb.) yapı atom
indeksleriyle tutulur (`boltz/data/feature/featurizerv2.py:1923-2015`); yalnız belirteç düzeyinde kırpılınca bu
indeksler öznitelik atomlarıyla uyuşmaz. Özgün `res_idx` korunur.
"""
from dataclasses import replace

import numpy as np

from kite2.engine.driver import EngineError
from kite2.engine.inputs import Box
from kite2.engine.structure import KiteTarget

E_LIGAND_TOO_LARGE = "E_LIGAND_TOO_LARGE"
E_CROP = "E_CROP"
NONPOLYMER = 3  # `boltz/data/const.py` chain_type_ids["NONPOLYMER"]
POCKET_MAX_DISTANCE = 6.0  # Boltz `pocket` kısıtı varsayılanı (`boltz/data/parse/schema.py:1527-1561`)


def select_tokens(tokens: np.ndarray, dists: np.ndarray, neighborhood_size: int, max_tokens: int,
                  max_tokens_protein: int, max_atoms: int | None = None) -> np.ndarray:
    """`AffinityCropper.crop` seçim döngüsü; seçilen `token_idx` değerleri artan sırada.

    `tokens` kırpılmamış belirteç tablosu (`token_idx` konumla aynı), `dists` her belirteç için uzaklık.
    KITE2: sıralama kararlı (`kind="stable"`): eşit uzaklıkta düşük belirteç indeksi önce (kaynakta varsayılan
    `np.argsort`, eşitlik sırası tanımsız).
    """
    valid = tokens["resolved_mask"].astype(bool)
    valid_tokens = tokens[valid]
    if not valid_tokens.size:
        raise EngineError(f"{E_CROP}: çözülmüş belirteç yok")
    # SOURCE_GAP: eşitlik sırası kaynakta tanımsız; kararlı sıralama.
    indices = np.argsort(np.asarray(dists, dtype=np.float64)[valid], kind="stable")

    cropped: set[int] = set()
    total_atoms = 0
    cropped_protein: set[int] = set()
    ligand_ids = set(valid_tokens[valid_tokens["mol_type"] == NONPOLYMER]["token_idx"])

    for idx in indices:
        token = valid_tokens[idx]
        chain_tokens = tokens[tokens["asym_id"] == token["asym_id"]]
        if len(chain_tokens) <= neighborhood_size:
            new_tokens = chain_tokens
        else:
            min_idx = token["res_idx"] - neighborhood_size
            max_idx = token["res_idx"] + neighborhood_size
            max_token_set = chain_tokens
            max_token_set = max_token_set[max_token_set["res_idx"] >= min_idx]
            max_token_set = max_token_set[max_token_set["res_idx"] <= max_idx]
            new_tokens = max_token_set[max_token_set["res_idx"] == token["res_idx"]]
            min_idx = max_idx = token["res_idx"]
            while new_tokens.size < neighborhood_size:
                min_idx = min_idx - 1
                max_idx = max_idx + 1
                new_tokens = max_token_set
                new_tokens = new_tokens[new_tokens["res_idx"] >= min_idx]
                new_tokens = new_tokens[new_tokens["res_idx"] <= max_idx]
                # KITE2: boşluklu res_idx'te pencere zincir dışına taşabilir; kaynak döngü burada sonsuza
                # gider (max_token_set tükenince büyüme durur). Tükenince dur.
                if new_tokens.size == max_token_set.size:
                    break

        new_indices = set(new_tokens["token_idx"]) - cropped
        new_atoms = np.sum(tokens[list(new_indices)]["atom_num"]) if new_indices else 0
        if (
            (len(new_indices) > (max_tokens - len(cropped)))
            or ((max_atoms is not None) and ((total_atoms + new_atoms) > max_atoms))
            or (len(cropped_protein | new_indices - ligand_ids) > max_tokens_protein)
        ):
            break
        cropped.update(new_indices)
        total_atoms += new_atoms
        cropped_protein.update(new_indices - ligand_ids)
    return np.array(sorted(cropped), dtype=np.int64)


def pocket_token_dists(tokens: np.ndarray, box: Box, query_asym: int) -> np.ndarray:
    """Sorgu ligandı belirteçleri -1 (her zaman ilk), diğerleri merkezin kutuya uzaklığı."""
    # SOURCE_GAP: kaynakta ligand belirteçlerine uzaklık; ligand koordinatı bilinmediği için kutuya uzaklık.
    d = box.distance(tokens["center_coords"])
    d[tokens["asym_id"] == query_asym] = -1.0
    return d


def crop_structure(kt: KiteTarget, keep: np.ndarray, pocket_contacts: list | None = None) -> KiteTarget:
    """Yalnız `keep` (atom maskesi) atomlarıyla yeni hedef; indeksler ve kısıtlar yeniden kurulur."""
    from boltz.data.types import InferenceOptions, ResidueConstraints

    tgt = kt.target
    st = tgt.structure
    keep = np.asarray(keep, dtype=bool)
    old_to_new = np.full(len(st.atoms), -1, dtype=np.int64)
    old_to_new[keep] = np.arange(int(keep.sum()))

    res_rows, res_old = [], []
    for r, res in enumerate(st.residues):
        a0, n = int(res["atom_idx"]), int(res["atom_num"])
        sel = keep[a0:a0 + n]
        if not sel.any():
            continue
        row = res.copy()
        first = int(old_to_new[a0 + int(np.argmax(sel))])
        row["atom_idx"] = first
        row["atom_num"] = int(sel.sum())
        for f in ("atom_center", "atom_disto"):
            new = old_to_new[int(res[f])]
            row[f] = int(new) if new >= 0 else first
        res_rows.append(row)
        res_old.append(r)
    residues = np.array(res_rows, dtype=st.residues.dtype)
    res_old_to_new = {o: i for i, o in enumerate(res_old)}

    chain_rows, chain_old = [], []
    for c, ch in enumerate(st.chains):
        r0, rn = int(ch["res_idx"]), int(ch["res_num"])
        kept = [res_old_to_new[r] for r in range(r0, r0 + rn) if r in res_old_to_new]
        if not kept:
            continue
        row = ch.copy()
        row["asym_id"] = len(chain_rows)
        row["res_idx"] = kept[0]
        row["res_num"] = len(kept)
        row["atom_idx"] = int(residues[kept[0]]["atom_idx"])
        row["atom_num"] = int(sum(int(residues[k]["atom_num"]) for k in kept))
        chain_rows.append(row)
        chain_old.append(c)
    chains = np.array(chain_rows, dtype=st.chains.dtype)
    chain_old_to_new = {o: i for i, o in enumerate(chain_old)}

    bonds = st.bonds[(old_to_new[st.bonds["atom_1"]] >= 0) & (old_to_new[st.bonds["atom_2"]] >= 0)].copy()
    for a in ("atom_1", "atom_2"):
        bonds[a] = old_to_new[bonds[a]]
    for r in ("res_1", "res_2"):
        bonds[r] = [res_old_to_new[int(x)] for x in bonds[r]]
    for c in ("chain_1", "chain_2"):
        bonds[c] = [chain_old_to_new[int(x)] for x in bonds[c]]

    atoms = st.atoms[keep].copy()
    coords = st.coords[keep].copy()
    ensemble = np.array([(0, len(coords))], dtype=st.ensemble.dtype)
    new_st = replace(st, atoms=atoms, bonds=bonds, residues=residues, chains=chains,
                     interfaces=st.interfaces[:0], mask=np.ones(len(chains), dtype=bool), coords=coords,
                     ensemble=ensemble)

    def remap(table):
        idx = table["atom_idxs"]
        ok = np.all(old_to_new[idx] >= 0, axis=1) if len(table) else np.zeros(0, dtype=bool)
        out = table[ok].copy()
        out["atom_idxs"] = old_to_new[out["atom_idxs"]]
        return out

    rc = tgt.residue_constraints
    new_rc = ResidueConstraints(**{f: remap(getattr(rc, f)) for f in (
        "rdkit_bounds_constraints", "chiral_atom_constraints", "stereo_bond_constraints",
        "planar_bond_constraints", "planar_ring_5_constraints", "planar_ring_6_constraints")})

    rec = tgt.record
    infos = []
    for new_c, old_c in enumerate(chain_old):
        infos.append(replace(rec.chains[old_c], chain_id=new_c, num_residues=int(chains[new_c]["res_num"])))
    options = InferenceOptions(pocket_constraints=pocket_contacts or [], contact_constraints=[])
    new_rec = replace(rec, structure=replace(rec.structure, num_chains=len(chains)), chains=infos,
                      inference_options=options)
    new_tgt = replace(tgt, record=new_rec, structure=new_st, residue_constraints=new_rc)
    report = dict(kt.report, crop_atoms=int(keep.sum()), crop_residues=len(residues), crop_chains=len(chains))
    return replace(kt, target=new_tgt, known_mask=kt.known_mask[keep].copy(),
                   known_coords=kt.known_coords[keep].copy(), report=report)


def pocket_crop(kt: KiteTarget, box: Box, cfg) -> tuple[KiteTarget, dict]:
    """Kırpılmış hedef ve kırpma raporu. `cfg`: `EngineConfig`."""
    from boltz.data.tokenize.boltz2 import tokenize_structure

    st = kt.target.structure
    query_asym = [int(c["asym_id"]) for c in st.chains if str(c["name"]) == kt.query_chain]
    if len(query_asym) != 1:
        raise EngineError(f"{E_CROP}: sorgu zinciri yok")
    query_asym = query_asym[0]
    tokens, _ = tokenize_structure(st)
    query_tok = tokens[tokens["asym_id"] == query_asym]
    if len(query_tok) > cfg.crop_max_tokens or int(query_tok["atom_num"].sum()) > cfg.crop_max_atoms:
        raise EngineError(f"{E_LIGAND_TOO_LARGE}: {len(query_tok)} belirteç")
    dists = pocket_token_dists(tokens, box, query_asym)
    sel = select_tokens(tokens, dists, cfg.crop_neighborhood, cfg.crop_max_tokens, cfg.crop_max_tokens_protein,
                        cfg.crop_max_atoms)
    if not set(query_tok["token_idx"]) <= set(sel.tolist()):
        raise EngineError(f"{E_CROP}: sorgu ligandı kırpmada eksik")
    keep = np.zeros(len(st.atoms), dtype=bool)
    for t in tokens[sel]:
        keep[int(t["atom_idx"]):int(t["atom_idx"]) + int(t["atom_num"])] = True

    contacts = None
    if cfg.pocket_condition:
        # SOURCE_GAP: cep kalıntısı tanımı (merkezi kutunun içinde olan protein belirteci) kaynakta yok.
        old_asym_to_new = {int(a): i for i, a in enumerate(sorted(set(tokens[sel]["asym_id"].tolist())))}
        inside = [t for t in tokens[sel] if t["mol_type"] != NONPOLYMER and dists[int(t["token_idx"])] == 0.0]
        contact_list = sorted({(old_asym_to_new[int(t["asym_id"])], int(t["res_idx"])) for t in inside})
        contacts = [(old_asym_to_new[query_asym], contact_list, POCKET_MAX_DISTANCE, False)]
    cropped = crop_structure(kt, keep, contacts)
    report = {
        "tokens_before": int(len(tokens)),
        "tokens_after": int(len(sel)),
        "protein_tokens_after": int((tokens[sel]["mol_type"] != NONPOLYMER).sum()),
        "atoms_after": int(keep.sum()),
        "query_tokens": int(len(query_tok)),
        "components_after": sorted({str(c["name"]) for c in cropped.target.structure.chains
                                    if int(c["mol_type"]) == NONPOLYMER and str(c["name"]) != kt.query_chain}),
        "max_selected_box_dist_A": float(dists[sel][dists[sel] >= 0].max()) if (dists[sel] >= 0).any() else 0.0,
        "pocket_contacts": 0 if contacts is None else len(contacts[0][1]),
    }
    return cropped, report
