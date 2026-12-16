"""Bilinen reseptör, bileşenler ve sorgu ligandından Boltz `Target` kurma (Plan 2 Görev 3).

Kurma kuralı (`docs/PLAN2_FORK.md` Görev 3):
1. Reseptör PDB'sindeki su dışı polimer kalıntıları zincir başına sırayla; standart amino asit dizi harfi,
   standart dışı amino asit Boltz `modifications` ile CCD koduyla. Şema `msa: empty` ile Boltz'un kendi
   `parse_boltz_schema` yoluna verilir.
2. Ayrıştırmadan sonra her protein zincirinin `res_idx`'i PDB numarasından yeniden yazılır (boşluk korunur;
   ekleme kodlu kalıntı ve sonrası 1 kaydırılır).
3. Bilinen koordinatlar (zincir, kalıntı sırası, atom adı) ile eşlenir; PDB'de olmayan şablon atomu serbesttir.
4. Su dışı HETATM bileşenleri CCD koduyla ayrı ligand varlığı, koordinatları bilinen; CCD karşılığı yoksa düşer.
5. Sorgu ligandı `query.sdf` grafiği ve stereosundan; başvuru konformeri Boltz'un SMILES yolu ile, tohumlu.
"""
import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kite2.engine.driver import EngineError
from kite2.engine.inputs import CaseInputs, read_query

E_RECEPTOR_MAP = "E_RECEPTOR_MAP"
E_RES_NUMBERING = "E_RES_NUMBERING"
E_LIGAND_BUILD = "E_LIGAND_BUILD"
E_CONFORMER = "E_CONFORMER"

WATER = {"HOH", "WAT", "DOD", "H2O"}
QUERY_CHAIN = "LIG"
COMPONENT_PREFIX = "H"
BACKBONE = ("N", "CA", "C")
# KITE2: Boltz eğitimde MSE'yi MET olarak okur (`boltz/data/parse/schema.py:843`); selenyum konumu SD'ye taşınır.
MSE_RENAME = {"SE": "SD"}


@dataclass
class PdbResidue:
    name: str
    resseq: int
    icode: str
    atoms: dict  # atom adı -> np.ndarray (3,)


@dataclass
class KiteTarget:
    target: object  # boltz.data.types.Target
    known_mask: np.ndarray  # (n_atoms,) bool
    known_coords: np.ndarray  # (n_atoms, 3) float64, reseptör çerçevesi; bilinmeyenlerde 0
    query_mol: object  # rdkit Mol, ağır atomlar
    ligand_atom_order: np.ndarray  # Boltz sorgu ligandı atomu k -> query_mol atom indeksi
    query_chain: str = QUERY_CHAIN
    report: dict = field(default_factory=dict)


def residue_indices(residues: list[PdbResidue]) -> list[int]:
    """`resSeq - ilk resSeq`; ekleme kodlu her kalıntı ve sonrası 1 kaydırılır. Artan olmalı."""
    out, shift = [], 0
    first = residues[0].resseq
    for res in residues:
        if res.icode.strip():
            shift += 1
        out.append(res.resseq - first + shift)
    if any(b <= a for a, b in zip(out, out[1:])):
        raise EngineError(f"{E_RES_NUMBERING}: artmayan kalıntı numarası")
    return out


def read_receptor(pdb: Path, mol_dir: Path) -> tuple[dict, list, dict]:
    """(protein zincirleri, bileşenler, rapor). Zincir: [PdbResidue]; bileşen: (zincir, PdbResidue)."""
    import gemmi
    from boltz.data import const

    st = gemmi.read_structure(str(pdb))
    st.remove_hydrogens()
    chains, components = {}, []
    report = {"water": 0, "dropped_residues": []}
    for chain in st[0]:
        name = chain.name.strip() or "A"
        for res in chain:
            atoms = {}
            for atom in res:
                if atom.name not in atoms:  # altloc varsa ilki
                    atoms[atom.name] = np.array(atom.pos.tolist(), dtype=np.float64)
            pr = PdbResidue(res.name, res.seqid.num, res.seqid.icode, atoms)
            if res.name in WATER:
                report["water"] += 1
                continue
            info = gemmi.find_tabulated_residue(res.name)
            is_aa = res.name in const.prot_letter_to_token.values() or (
                info is not None and info.is_amino_acid() and all(a in atoms for a in BACKBONE))
            if is_aa:
                chains.setdefault(name, []).append(pr)
            else:
                components.append((name, pr))
    if not chains:
        raise EngineError(f"{E_RECEPTOR_MAP}: protein zinciri yok")
    for name, residues in chains.items():
        kept = []
        for res in residues:
            standard = res.name in const.prot_letter_to_token.values() or res.name == "MSE"
            if not standard and not (Path(mol_dir) / f"{res.name}.pkl").exists():
                report["dropped_residues"].append(f"{name}:{res.resseq}{res.icode.strip()}:{res.name}")
                continue
            kept.append(res)
        chains[name] = kept
    return chains, components, report


def _protein_entry(name: str, residues: list[PdbResidue]) -> dict:
    from boltz.data import const

    seq, mods = [], []
    for i, res in enumerate(residues):
        if res.name == "MSE":
            seq.append("M")
        elif res.name in const.prot_token_to_letter and res.name != "UNK":
            seq.append(const.prot_token_to_letter[res.name])
        else:
            seq.append("X")
            mods.append({"position": i + 1, "ccd": res.name})
    entry = {"id": name, "sequence": "".join(seq), "msa": "empty"}
    if mods:
        entry["modifications"] = mods
    return {"protein": entry}


def query_smiles(query_mol) -> tuple[str, list[int]]:
    """Kanonik izomerik SMILES ve SMILES atom sırası -> sorgu atom indeksi."""
    from rdkit import Chem

    smiles = Chem.MolToSmiles(query_mol, isomericSmiles=True, canonical=True)
    order = [int(x) for x in query_mol.GetProp("_smilesAtomOutputOrder").strip("[]").split(",") if x.strip()]
    return smiles, order


def seeded_compute_3d_conformer(seed: int):
    """KITE2: `boltz/data/parse/schema.py:200-254` kopyası; tek fark `randomSeed`. Boltz tohum vermez
    (`--seed` bunu sabitlemez); burada başvuru konformeri koşu tohumuyla belirlenimci."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    def compute_3d_conformer(mol, version: str = "v3") -> bool:
        if version == "v3":
            options = AllChem.ETKDGv3()
        else:
            options = AllChem.ETKDGv2()
        options.clearConfs = False
        options.randomSeed = int(seed) % (2**31)  # KITE2: tohum
        conf_id = -1
        try:
            conf_id = AllChem.EmbedMolecule(mol, options)
            if conf_id == -1:
                print(f"WARNING: RDKit ETKDGv3 failed for {Chem.MolToSmiles(AllChem.RemoveHs(mol))}; "
                      "random coordinates")
                options.useRandomCoords = True
                conf_id = AllChem.EmbedMolecule(mol, options)
            AllChem.UFFOptimizeMolecule(mol, confId=conf_id, maxIters=1000)
        except RuntimeError:
            pass
        except ValueError:
            pass
        if conf_id != -1:
            conformer = mol.GetConformer(conf_id)
            conformer.SetProp("name", "Computed")
            conformer.SetProp("coord_generation", f"ETKDG{version}")
            return True
        return False

    return compute_3d_conformer


@contextmanager
def _patched_conformer(seed: int):
    from boltz.data.parse import schema

    original = schema.compute_3d_conformer
    schema.compute_3d_conformer = seeded_compute_3d_conformer(seed)
    try:
        yield
    finally:
        schema.compute_3d_conformer = original


def build_target(case: CaseInputs, seed: int, mol_dir: Path, canonicals: dict | None = None,
                 name: str = "kite2", receptor: tuple | None = None) -> KiteTarget:
    """Boltz `Target` ve sabit atom bilgisi. `canonicals` verilmezse `load_canonicals(mol_dir)`."""
    from boltz.data.mol import load_canonicals
    from boltz.data.parse.schema import parse_boltz_schema
    from rdkit import Chem

    mol_dir = Path(mol_dir)
    query = read_query(case.query_sdf)
    if receptor is None:
        chains, components, report = read_receptor(case.receptor_pdb, mol_dir)
    else:  # tarama kipi: aynı reseptörün önceden okunmuş hali (salt okunur kullanılır)
        chains, components, report = receptor[0], receptor[1], copy.deepcopy(receptor[2])
    chain_res_idx = {c: residue_indices(r) for c, r in chains.items() if r}

    sequences = [_protein_entry(c, r) for c, r in chains.items() if r]
    kept_components, dropped = [], []
    for chain_name, res in components:
        if not (mol_dir / f"{res.name}.pkl").exists():
            dropped.append({"chain": chain_name, "resseq": res.resseq, "name": res.name, "reason": "no_ccd"})
            continue
        comp_id = f"{COMPONENT_PREFIX}{len(kept_components) + 1}"
        kept_components.append((comp_id, chain_name, res))
        sequences.append({"ligand": {"id": comp_id, "ccd": res.name}})
    smiles, smiles_order = query_smiles(query)
    sequences.append({"ligand": {"id": QUERY_CHAIN, "smiles": smiles}})

    if canonicals is None:
        canonicals = load_canonicals(mol_dir)
    try:
        with _patched_conformer(seed):
            target = parse_boltz_schema(name, {"version": 1, "sequences": sequences}, canonicals, mol_dir,
                                        boltz_2=True)
    except Exception as e:  # noqa: BLE001
        raise EngineError(f"{E_LIGAND_BUILD}: {type(e).__name__}: {e}") from e

    st = target.structure
    n_atoms = len(st.atoms)
    known_mask = np.zeros(n_atoms, dtype=bool)
    known_coords = np.zeros((n_atoms, 3), dtype=np.float64)
    free_atoms, dropped_pdb_atoms = 0, 0
    comp_by_id = {c[0]: c for c in kept_components}
    for chain in st.chains:
        cname = str(chain["name"])
        r0, nres = int(chain["res_idx"]), int(chain["res_num"])
        if cname in chain_res_idx:
            pdb_residues = chains[cname]
            if nres != len(pdb_residues):
                raise EngineError(f"{E_RECEPTOR_MAP}: {cname}: kalıntı sayısı {nres} != {len(pdb_residues)}")
            st.residues["res_idx"][r0:r0 + nres] = chain_res_idx[cname]
        elif cname in comp_by_id:
            pdb_residues = [comp_by_id[cname][2]]
        else:
            continue
        for k, pdb_res in enumerate(pdb_residues):
            res = st.residues[r0 + k]
            a0, na = int(res["atom_idx"]), int(res["atom_num"])
            pdb_atoms = dict(pdb_res.atoms)
            if pdb_res.name == "MSE":
                pdb_atoms = {MSE_RENAME.get(n, n): xyz for n, xyz in pdb_atoms.items()}
            used = set()
            for i in range(a0, a0 + na):
                aname = str(st.atoms[i]["name"])
                if aname in pdb_atoms:
                    known_mask[i] = True
                    known_coords[i] = pdb_atoms[aname]
                    used.add(aname)
                else:
                    free_atoms += 1
            dropped_pdb_atoms += len(set(pdb_atoms) - used)
            if cname in chain_res_idx:
                names = {str(st.atoms[i]["name"]) for i in range(a0, a0 + na) if known_mask[i]}
                if not all(b in names for b in BACKBONE):
                    raise EngineError(f"{E_RECEPTOR_MAP}: {cname}:{pdb_res.resseq}{pdb_res.icode.strip()} "
                                      "omurga atomu eşlenemedi")
            elif not used:
                raise EngineError(f"{E_RECEPTOR_MAP}: bileşen {pdb_res.name} hiçbir atomu eşlenmedi")

    st.atoms["coords"][known_mask] = known_coords[known_mask].astype(np.float32)
    st.coords["coords"][known_mask] = known_coords[known_mask].astype(np.float32)

    # Sorgu ligandı: Boltz atom sırası SMILES sırasıdır (`schema.py:1242-1280`).
    lig_chain = [c for c in st.chains if str(c["name"]) == QUERY_CHAIN]
    if len(lig_chain) != 1:
        raise EngineError(f"{E_LIGAND_BUILD}: sorgu zinciri bulunamadı")
    lig_atoms = int(lig_chain[0]["atom_num"])
    lig_mol = next(iter(target.extra_mols.values()))
    order = np.asarray(smiles_order, dtype=np.int64)
    if lig_atoms != query.GetNumAtoms() or len(order) != lig_atoms or lig_mol.GetNumAtoms() != lig_atoms:
        raise EngineError(f"{E_LIGAND_BUILD}: atom sayısı uyuşmuyor")
    for k in range(lig_atoms):
        if lig_mol.GetAtomWithIdx(k).GetAtomicNum() != query.GetAtomWithIdx(int(order[k])).GetAtomicNum():
            raise EngineError(f"{E_LIGAND_BUILD}: element sırası uyuşmuyor")
    built = Chem.MolToSmiles(Chem.RemoveHs(lig_mol, sanitize=False), isomericSmiles=True)
    if Chem.CanonSmiles(built) != Chem.CanonSmiles(smiles):
        raise EngineError(f"{E_LIGAND_BUILD}: kurulan ligand sorguyla aynı değil")

    report.update(
        protein_chains={c: len(r) for c, r in chains.items() if r},
        protein_residues=sum(len(r) for r in chains.values()),
        components_kept=[{"id": c[0], "chain": c[1], "resseq": c[2].resseq, "name": c[2].name}
                         for c in kept_components],
        components_dropped=dropped,
        free_template_atoms=free_atoms,
        dropped_pdb_atoms=dropped_pdb_atoms,
        query_heavy_atoms=lig_atoms,
        query_smiles=smiles,
        total_atoms=n_atoms,
        total_tokens_estimate=sum(len(r) for r in chains.values())
        + sum(int(c["atom_num"]) for c in st.chains if int(c["mol_type"]) == 3),
    )
    return KiteTarget(target=target, known_mask=known_mask, known_coords=known_coords, query_mol=query,
                      ligand_atom_order=order, report=report)
