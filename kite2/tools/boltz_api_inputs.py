"""Boltz API (boltz-2.1) structure-and-binding girdisi üretir (ADR-K2-12).

Her vaka için iki değişke yazılır:
  blind          : dondurulmuş Boltz-2 kolu ile aynı bilgi (dizi + SMILES, otomatik MSA)
  pocket_template: + hazırlanmış reseptör kalıbı (ligandsız, kuvvetli) + cep kısıtı

Cep kalıntıları yalnız docking kutusundan (`box.json`) türetilir: ağır atomlarından biri kutunun içinde
olan kalıntılar. Kristal ligand koordinatları okunmaz. Kalıp dosyası `reseptor_hazirlanmis.pdb`'den
yalnız polimer zincirleri (ATOM kayıtları) alınarak yazılır.

Kullanım:
  python tools/boltz_api_inputs.py --ids IDS --out DIR [--samples 5]
"""
import argparse
import base64
import json
from pathlib import Path

import gemmi
import yaml

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data/bench_f/inputs"
LIGAND_CHAIN = "L"
POCKET_MAX_DIST_A = 6.0  # SOURCE_GAP: Boltz belgesi 4-8 Å öneriyor; orta değer


def load_case(pdb_id: str) -> dict:
    case = INPUTS / pdb_id
    spec = yaml.safe_load((case / "boltz_girdi.yaml").read_text())
    proteins, smiles = [], None
    for item in spec["sequences"]:
        if "protein" in item:
            ids = item["protein"]["id"]
            proteins.append({"chain_ids": ids if isinstance(ids, list) else [ids], "value": item["protein"]["sequence"]})
        elif "ligand" in item:
            if smiles is not None:
                raise ValueError(f"{pdb_id}: birden çok ligand")
            smiles = item["ligand"]["smiles"]
    if smiles is None:
        raise ValueError(f"{pdb_id}: ligand yok")
    box = json.loads((case / "docking_girdileri/box.json").read_text())
    return {"case": case, "proteins": proteins, "smiles": smiles, "box": box}


def receptor_template(case: Path) -> tuple[gemmi.Structure, str]:
    st = gemmi.read_structure(str(case / "reseptor_hazirlanmis.pdb"))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_empty_chains()
    return st, st.make_pdb_string(gemmi.PdbWriteOptions(minimal=True))


MIN_IDENTITY = 0.9  # SOURCE_GAP: kalıp zinciri girdi dizisinin aynı proteini olmalı


def _identity(seq: str, chain: gemmi.Chain) -> float:
    polymer = chain.get_polymer()
    aln = gemmi.align_sequence_to_polymer(gemmi.expand_one_letter_sequence(seq, gemmi.ResidueKind.AA),
                                          polymer, gemmi.PolymerType.PeptideL)
    return aln.match_count / max(1, polymer.length())


def _atoms_in_box(chain: gemmi.Chain, box: dict) -> int:
    lo = [c - s / 2 for c, s in zip(box["center_A"], box["size_A"])]
    hi = [c + s / 2 for c, s in zip(box["center_A"], box["size_A"])]
    return sum(1 for r in chain for a in r
               if a.element.name != "H" and all(lo[d] <= a.pos[d] <= hi[d] for d in range(3)))


def chain_map(st: gemmi.Structure, proteins: list[dict], box: dict) -> dict[str, tuple[str, str]]:
    """Girdi zincir kimliği -> (kalıp zincir kimliği, girdi dizisi).

    Aynı ad ve yeterli dizi kimliği varsa o; yoksa kimliği MIN_IDENTITY üstündeki kullanılmamış zincirler
    arasından kutuda en çok ağır atomu olan. Eşlenemeyen girdi zinciri kalıpsız kalır.
    """
    model = st[0]
    tmpl = {ch.name: ch for ch in model if ch.get_polymer().length() > 0}
    out, used = {}, set()
    pending = []
    for prot in proteins:
        for cid in prot["chain_ids"]:
            if cid in tmpl and _identity(prot["value"], tmpl[cid]) >= MIN_IDENTITY:
                out[cid] = (cid, prot["value"])
                used.add(cid)
            else:
                pending.append((cid, prot["value"]))
    for cid, seq in pending:
        cands = [(_atoms_in_box(ch, box), name) for name, ch in tmpl.items()
                 if name not in used and _identity(seq, ch) >= MIN_IDENTITY]
        if cands:
            _, name = max(cands)
            out[cid] = (name, seq)
            used.add(name)
    return out


def pocket_residues(st: gemmi.Structure, cmap: dict, box: dict) -> dict[str, list[int]]:
    lo = [c - s / 2 for c, s in zip(box["center_A"], box["size_A"])]
    hi = [c + s / 2 for c, s in zip(box["center_A"], box["size_A"])]
    model = st[0]
    res = {}
    for in_cid, (t_cid, seq) in cmap.items():
        chain = model[t_cid]
        polymer = chain.get_polymer()
        aln = gemmi.align_sequence_to_polymer(gemmi.expand_one_letter_sequence(seq, gemmi.ResidueKind.AA),
                                              polymer, gemmi.PolymerType.PeptideL)
        # hizalamada polimer kalıntısı -> girdi dizisi indisi (0 tabanlı)
        idx_map, si, pi = {}, 0, 0
        for op, n in _cigar(aln.cigar_str()):
            for _ in range(n):
                if op == "M":
                    idx_map[pi] = si
                    si += 1
                    pi += 1
                elif op == "I":
                    si += 1
                else:
                    pi += 1
        picked = []
        for k, r in enumerate(polymer):
            inside = any(a.element.name != "H" and all(lo[d] <= a.pos[d] <= hi[d] for d in range(3)) for a in r)
            if inside and k in idx_map:
                picked.append(idx_map[k])
        if picked:
            res[in_cid] = sorted(set(picked))
    return res


def _cigar(s: str):
    num = ""
    for ch in s:
        if ch.isdigit():
            num += ch
        else:
            yield ch, int(num)
            num = ""


def build(pdb_id: str, samples: int, seed: int | None = None) -> dict:
    c = load_case(pdb_id)
    entities = [{"type": "protein", "chain_ids": p["chain_ids"], "value": p["value"]} for p in c["proteins"]]
    entities.append({"type": "ligand_smiles", "chain_ids": [LIGAND_CHAIN], "value": c["smiles"]})
    opts = {"model_options": {"seed": seed}} if seed is not None else {}
    blind = {"entities": entities, "num_samples": samples, **opts}
    st, pdb_text = receptor_template(c["case"])
    cmap = chain_map(st, c["proteins"], c["box"])
    pocket = pocket_residues(st, cmap, c["box"])
    tmpl = {
        "entities": entities,
        "num_samples": samples,
        **opts,
        "templates": [{
            "template_structure": {"type": "base64", "media_type": "chemical/x-pdb",
                                   "data": base64.b64encode(pdb_text.encode()).decode()},
            "template_chains": [{"input_chain_id": i, "template_chain_id": t} for i, (t, _) in cmap.items()],
            "force_threshold_angstroms": 1.0,
        }],
    }
    # Kutu içinde kalıntı yoksa (kayıtta n_pocket boş) cep kısıtı konmaz; yalnız kalıp kalır.
    if pocket:
        tmpl["constraints"] = [{"type": "pocket", "binder_chain_id": LIGAND_CHAIN, "contact_residues": pocket,
                                "max_distance_angstrom": POCKET_MAX_DIST_A}]
    meta = {"pdb_id": pdb_id, "chain_map": {i: t for i, (t, _) in cmap.items()},
            "n_pocket": {k: len(v) for k, v in pocket.items()}, "unmapped_chains":
            [cid for p in c["proteins"] for cid in p["chain_ids"] if cid not in cmap]}
    return {"blind": blind, "pocket_template": tmpl, "meta": meta}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ids", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metas = []
    for pdb_id in Path(a.ids).read_text().split():
        if not (INPUTS / pdb_id / "boltz_girdi.yaml").exists():
            # hazırlıkta bütün kollar için başarısız vaka; paydada başarısız kalır
            metas.append({"pdb_id": pdb_id, "skipped": "E_NO_BOLTZ_INPUT"})
            continue
        r = build(pdb_id, a.samples, a.seed)
        for v in ("blind", "pocket_template"):
            (out / f"{pdb_id}.{v}.json").write_text(json.dumps(r[v]))
        metas.append(r["meta"])
    (out / "inputs_meta.json").write_text(json.dumps(metas, indent=1))
    print(json.dumps(metas, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
